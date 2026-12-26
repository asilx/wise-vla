"""WISE policy with a pretrained VLM, graph reasoning and metric object feedback."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backbones import build_backbone
from .config import WISEConfig
from .graph import GraphBatch
from .metric import PoseFeatures
from .nn.action_expert import ActionExpert, BlockKV
from .nn.attention import RMSNorm
from .nn.graph_encoder import GraphEncoder
from .nn.pose_encoder import GoalPoseEncoder, GoalPoseHead


@dataclass
class ActionContext:
    visual: Tensor
    visual_mask: Tensor
    action_memory: Tensor
    action_memory_mask: Tensor
    target_condition: Tensor | None
    pose_condition: Tensor | None
    kv_cache: tuple[BlockKV, ...] | None = None


@dataclass
class PolicyContext:
    visual: Tensor
    visual_mask: Tensor
    graph: Tensor
    graph_mask: Tensor
    target_logits: Tensor
    target_condition: Tensor | None = None
    pose: PoseFeatures | None = None
    pose_tokens: Tensor | None = None
    pose_condition: Tensor | None = None

    def for_actions(self, conditioning="full") -> ActionContext:
        """Select this chunk's conditioning streams. Supervision uses the original nodes."""
        if conditioning not in {"full", "graph", "pose", "none"}:
            raise ValueError("conditioning must be full, graph, pose or none")
        use_graph = conditioning in {"full", "graph"}
        memory = self.graph if use_graph else torch.zeros_like(self.graph[:, :1])
        mask = self.graph_mask if use_graph else torch.ones_like(self.graph_mask[:, :1])
        update = None
        if self.pose is not None and conditioning in {"full", "pose"}:
            memory = torch.cat((memory, self.pose_tokens.to(memory.dtype)), dim=1)
            mask = torch.cat((mask, self.pose.valid[:, None].expand(-1, 2)), dim=1)
            update = self.pose_condition
        return ActionContext(
            self.visual,
            self.visual_mask,
            memory,
            mask,
            self.target_condition if use_graph else None,
            update,
        )


class WISEVLA(nn.Module):
    def __init__(self, config: WISEConfig, backbone=None):
        super().__init__()
        self.config = config
        self.backbone = backbone if backbone is not None else build_backbone(config.vlm)
        if config.vlm.backend == "qwen3_vl":
            resolved = getattr(self.backbone.model.config, "_commit_hash", None)
            if resolved:
                config.vlm.revision = resolved
        dim = config.hidden_dim
        self.visual_projection = nn.Sequential(
            nn.Linear(self.backbone.output_dim, dim), RMSNorm(dim)
        )
        self.semantic_projection = nn.Sequential(
            nn.Linear(self.backbone.output_dim, dim), RMSNorm(dim)
        )
        self.graph_encoder = GraphEncoder(config)
        self.action_expert = ActionExpert(config)
        self.target_projection = (
            nn.Linear(config.graph.node_feature_dim, dim, bias=False)
            if config.action.condition_on_target
            else None
        )
        self.relative_target_projection = (
            nn.Linear(4, dim, bias=False)
            if config.action.target_reference_node_type is not None
            else None
        )
        self.goal_head = GoalPoseHead(dim) if config.action.condition_on_pose else None
        self.pose_encoder = GoalPoseEncoder(dim) if config.action.condition_on_pose else None

    def encode(self, vlm_inputs: dict, graph: GraphBatch) -> PolicyContext:
        features = self.backbone(vlm_inputs)
        if (
            features.tokens.shape[0] != graph.node_mask.shape[0]
            or features.mask.shape != features.tokens.shape[:2]
            or features.node_semantics.shape[:2] != graph.node_mask.shape
        ):
            raise ValueError(
                "VLM tokens, attention masks and node labels must match the graph batch"
            )
        dtype = self.visual_projection[0].weight.dtype
        visual = self.visual_projection(features.tokens.to(dtype))
        semantics = self.semantic_projection(features.node_semantics.to(dtype))
        nodes, mask = self.graph_encoder(graph, semantics, visual, features.mask)
        targets = self.graph_encoder.target_logits(nodes, mask, visual, features.mask)
        target_condition = None
        if self.target_projection is not None:
            # Logits already mask padded nodes. On empty graphs discard all probability mass.
            weights = targets.softmax(dim=-1, dtype=torch.float32).masked_fill(~graph.node_mask, 0)
            attributes = (weights.unsqueeze(-1) * graph.features).sum(dim=1)
            target_condition = self.target_projection(attributes.to(dtype))
            if self.relative_target_projection is not None:
                reference = graph.node_mask & graph.node_types.eq(
                    self.config.action.target_reference_node_type
                )
                origin = (reference.unsqueeze(-1) * graph.features[..., :3]).sum(dim=1)
                offset = (attributes[:, :3] - origin).masked_fill(
                    reference.sum(1, keepdim=True) != 1, 0
                )
                distance = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
                relative = torch.cat((offset, distance), dim=-1)
                target_condition = target_condition + self.relative_target_projection(
                    relative.to(dtype)
                )
        context = PolicyContext(visual, features.mask, nodes, mask, targets, target_condition)
        if self.pose_encoder is not None and graph.metric_goal is not None:
            context.pose = graph.metric_goal.features(graph, self.config.action.pose_scale)
            context.pose_tokens, context.pose_condition = self.pose_encoder(context.pose)
        return context

    def _valid_actions(self, actions, mask, batch_size, *, name="actions"):
        expected = (batch_size, self.config.action.horizon, self.config.action.dim)
        if actions.shape != expected:
            raise ValueError(f"Expected {name} with shape {expected}, got {tuple(actions.shape)}")
        if mask is None:
            mask = torch.ones_like(actions, dtype=torch.bool)
        elif mask.shape == expected[:2]:
            mask = mask[..., None].expand_as(actions)
        if mask.shape != actions.shape or mask.dtype != torch.bool:
            raise ValueError("action_mask must be bool [B,H] or [B,H,A]")
        if not mask.flatten(1).any(1).all():
            raise ValueError("Every sample needs at least one valid action")
        if not torch.isfinite(actions[mask]).all():
            raise ValueError(f"Non-finite {name} at valid action positions")
        return mask

    def forward(
        self,
        vlm_inputs: dict,
        graph: GraphBatch,
        state: Tensor,
        actions: Tensor,
        action_mask: Tensor | None = None,
        *,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        mask_relations: bool = True,
    ):
        b = graph.node_mask.shape[0]
        valid = self._valid_actions(actions, action_mask, b)
        if state.shape != (b, self.config.action.state_dim) or not torch.isfinite(state).all():
            raise ValueError("Invalid proprioceptive state")
        pair_mask = graph.node_mask[:, :, None] & graph.node_mask[:, None, :]
        pair_mask &= ~torch.eye(pair_mask.shape[1], dtype=torch.bool, device=state.device)[None]
        hidden = torch.zeros_like(pair_mask)
        input_graph = graph
        if self.training and mask_relations and self.config.graph.relation_loss_weight > 0:
            selected = (
                torch.rand(pair_mask.shape, device=state.device)
                < self.config.graph.relation_mask_probability
            )
            selected = torch.triu(selected, diagonal=1)
            hidden = (selected | selected.transpose(1, 2)) & pair_mask
            input_graph = graph.with_edges(graph.edges.masked_fill(hidden[..., None], 0))
        context = self.encode(vlm_inputs, input_graph)
        if noise is None:
            noise = torch.randn_like(actions)
        if noise.shape != actions.shape or not torch.isfinite(noise[valid]).all():
            raise ValueError("Invalid flow noise")
        if time is None:
            time = (
                torch.randn(b, device=state.device).sigmoid()
                if self.config.action.time_sampling == "logit_normal"
                else torch.rand(b, device=state.device)
            )
        if time.shape != (b,) or not ((time >= 0) & (time <= 1)).all():
            raise ValueError("time must be [B] in [0,1]")
        clean, noise = torch.where(valid, actions, 0), torch.where(valid, noise, 0)
        # Rectified flow convention: t=0 Gaussian noise, t=1 demonstration action.
        noisy = (1 - time[:, None, None]) * noise + time[:, None, None] * clean
        prediction = self.action_expert(noisy, time, state, context.for_actions(), valid)
        flow_loss = (
            (prediction.float() - (clean - noise).float()).square() * valid
        ).sum() / valid.sum()
        relation_logits = self.graph_encoder.relation_logits(context.graph)
        relation_errors = F.binary_cross_entropy_with_logits(
            relation_logits.float(), graph.edges.float(), reduction="none"
        ).mean(-1)
        relation_loss = (relation_errors * hidden).sum() / hidden.sum().clamp_min(1)
        labeled = graph.target.ne(-100)
        target_loss = (
            F.cross_entropy(context.target_logits[labeled].float(), graph.target[labeled])
            if labeled.any()
            else context.graph.sum() * 0
        )
        goal_loss = flow_loss.new_zeros(())
        if context.pose is not None and self.config.graph.goal_loss_weight > 0:
            logits = self.goal_head(context.graph, context.graph_mask)
            roles = context.pose.roles
            goal_loss = F.cross_entropy(
                logits.flatten(0, 1), roles.flatten(), reduction="sum"
            ) / roles.ne(-100).sum().clamp_min(1)
        loss = (
            flow_loss
            + self.config.graph.relation_loss_weight * relation_loss
            + self.config.graph.target_loss_weight * target_loss
            + self.config.graph.goal_loss_weight * goal_loss
        )
        return {
            "loss": loss,
            "flow_loss": flow_loss,
            "relation_loss": relation_loss,
            "target_loss": target_loss,
            "goal_loss": goal_loss,
            "target_logits": context.target_logits,
        }

    @torch.no_grad()
    def sample_actions(
        self,
        vlm_inputs,
        graph,
        state,
        *,
        noise=None,
        action_mask=None,
        steps=None,
        solver=None,
        generator=None,
        ablate_graph=False,
        conditioning="full",
        use_kv_cache=True,
    ):
        """Encode observations once, integrate a velocity field, return normalized actions.

        ablate_graph removes every structured path, including graph-derived poses.
        conditioning="pose" retains metric geometry without neural graph attention.
        Set use_kv_cache=False to trade repeated cross-attention projections for less memory.
        """
        if self.training:
            raise RuntimeError("Call model.eval() before sampling actions")
        if ablate_graph:
            if conditioning != "full":
                raise ValueError("Use either ablate_graph or conditioning")
            conditioning = "none"
        return self.sample_encoded(
            self.encode(vlm_inputs, graph),
            state,
            noise=noise,
            action_mask=action_mask,
            steps=steps,
            solver=solver,
            generator=generator,
            conditioning=conditioning,
            use_kv_cache=use_kv_cache,
        )

    @torch.no_grad()
    def sample_encoded(
        self,
        observation: PolicyContext,
        state,
        *,
        noise=None,
        action_mask=None,
        steps=None,
        solver=None,
        generator=None,
        conditioning="full",
        use_kv_cache=True,
    ):
        """Reuse the same VLM/graph encoding across paired action-path ablations."""
        if self.training:
            raise RuntimeError("Call model.eval() before sampling actions")
        cfg = self.config.action
        steps = cfg.inference_steps if steps is None else steps
        solver = cfg.solver if solver is None else solver
        if not isinstance(steps, int) or steps < 1 or solver not in {"euler", "heun"}:
            raise ValueError("Invalid integration steps or solver")
        b = observation.visual.shape[0]
        if state.shape != (b, cfg.state_dim) or not torch.isfinite(state).all():
            raise ValueError("Invalid proprioceptive state")
        shape = (b, cfg.horizon, cfg.dim)
        x = (
            torch.randn(shape, device=state.device, generator=generator)
            if noise is None
            else noise.clone()
        )
        valid = self._valid_actions(x, action_mask, b, name="noise")
        x = torch.where(valid, x, 0)
        context = observation.for_actions(conditioning)
        # Keep projections local to this solve, after selecting graph and pose inputs.
        # A single Euler evaluation has nothing to reuse.
        if (
            use_kv_cache
            and (steps > 1 or solver == "heun")
            and isinstance(self.action_expert, ActionExpert)
        ):
            context.kv_cache = self.action_expert.project_kv(context)
        dt = 1.0 / steps
        for i in range(steps):
            time = torch.full((b,), i * dt, device=state.device)
            velocity = self.action_expert(x, time, state, context, valid)
            proposal = x + dt * velocity
            if solver == "heun":
                next_time = torch.full((b,), (i + 1) * dt, device=state.device)
                next_velocity = self.action_expert(proposal, next_time, state, context, valid)
                x = x + 0.5 * dt * (velocity + next_velocity)
            else:
                x = proposal
        return x.masked_fill(~valid, 0)

    def parameter_counts(self):
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
