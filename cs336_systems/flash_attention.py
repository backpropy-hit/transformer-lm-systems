import math
import torch


class FlashAttentionPyTorch(torch.autograd.Function):
    """Pure PyTorch reference implementation of FlashAttention-2 (tiled online softmax)."""

    @staticmethod
    def forward(
        ctx,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        is_causal: bool = False,
        block_q: int = 32,
        block_k: int = 32,
    ) -> torch.Tensor:
        """
        Args:
            Q: (..., N_q, d)
            K: (..., N_k, d)
            V: (..., N_k, d)
            is_causal: Apply causal mask (q_idx >= k_idx) if True.
            block_q: Query tile size (B_q).
            block_k: Key/Value tile size (B_k).

        Returns:
            O: (..., N_q, d)
        """
        orig_dtype = Q.dtype
        *batch_dims, N_q, d = Q.shape
        N_k = K.shape[-2]
        scale = 1.0 / math.sqrt(d)

        # Accumulate in float32 for numerical stability
        Qf = Q.float()
        Kf = K.float()
        Vf = V.float()

        O = torch.zeros_like(Qf)
        L = torch.empty((*batch_dims, N_q), device=Q.device, dtype=torch.float32)

        num_q_tiles = math.ceil(N_q / block_q)
        num_k_tiles = math.ceil(N_k / block_k)

        for i in range(num_q_tiles):
            q_start = i * block_q
            q_end = min(q_start + block_q, N_q)
            Q_i = Qf[..., q_start:q_end, :]  # (..., B_q, d)

            # Running statistics for this query tile
            m_i = torch.full((*batch_dims, q_end - q_start), float("-inf"), device=Q.device, dtype=torch.float32)
            l_i = torch.zeros((*batch_dims, q_end - q_start), device=Q.device, dtype=torch.float32)
            O_i = torch.zeros((*batch_dims, q_end - q_start, d), device=Q.device, dtype=torch.float32)

            for j in range(num_k_tiles):
                k_start = j * block_k
                k_end = min(k_start + block_k, N_k)

                # Under causal masking, keys strictly after the last query in this tile contribute nothing
                if is_causal and k_start >= q_end:
                    break

                K_j = Kf[..., k_start:k_end, :]  # (..., B_k, d)
                V_j = Vf[..., k_start:k_end, :]  # (..., B_k, d)

                # Tile attention scores: (..., B_q, B_k)
                S_ij = torch.matmul(Q_i, K_j.transpose(-1, -2)) * scale

                if is_causal and k_end > q_start:
                    q_idx = torch.arange(q_start, q_end, device=Q.device)[:, None]
                    k_idx = torch.arange(k_start, k_end, device=Q.device)[None, :]
                    S_ij = S_ij.masked_fill(q_idx < k_idx, float("-inf"))

                # Online softmax update
                m_new = torch.maximum(m_i, S_ij.max(dim=-1).values)
                alpha = torch.exp(m_i - m_new)  # rescale factor for previous accumulator
                P_tilde = torch.exp(S_ij - m_new.unsqueeze(-1))

                l_i = alpha * l_i + P_tilde.sum(dim=-1)
                O_i = O_i * alpha.unsqueeze(-1) + torch.matmul(P_tilde, V_j)
                m_i = m_new

            # Finalize this query tile
            O[..., q_start:q_end, :] = O_i / l_i.unsqueeze(-1)
            L[..., q_start:q_end] = m_i + torch.log(l_i)

        # Save ONLY Q, K, V, O, and the 1D-per-row logsumexp L (no N x N matrix saved!)
        ctx.save_for_backward(Q, K, V, O.to(orig_dtype), L)
        ctx.is_causal = is_causal
        ctx.scale = scale
        ctx.block_q = block_q
        ctx.block_k = block_k
        return O.to(orig_dtype)

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, O, L = ctx.saved_tensors
        is_causal = ctx.is_causal
        scale = ctx.scale
        block_q = ctx.block_q
        block_k = ctx.block_k
        orig_dtype = Q.dtype

        Qf, Kf, Vf, Of, dOf = Q.float(), K.float(), V.float(), O.float(), dO.float()
        N_q = Q.shape[-2]
        N_k = K.shape[-2]

        # Precompute D = rowsum(O * dO), shape (..., N_q, 1)
        D = (Of * dOf).sum(dim=-1, keepdim=True)

        dQ = torch.zeros_like(Qf)
        dK = torch.zeros_like(Kf)
        dV = torch.zeros_like(Vf)

        num_q_tiles = math.ceil(N_q / block_q)
        num_k_tiles = math.ceil(N_k / block_k)

        for i in range(num_q_tiles):
            q_start = i * block_q
            q_end = min(q_start + block_q, N_q)

            Q_i = Qf[..., q_start:q_end, :]
            dO_i = dOf[..., q_start:q_end, :]
            L_i = L[..., q_start:q_end].unsqueeze(-1)  # (..., B_q, 1)
            D_i = D[..., q_start:q_end, :]             # (..., B_q, 1)

            for j in range(num_k_tiles):
                k_start = j * block_k
                k_end = min(k_start + block_k, N_k)

                if is_causal and k_start >= q_end:
                    break

                K_j = Kf[..., k_start:k_end, :]
                V_j = Vf[..., k_start:k_end, :]

                # Recompute S_ij and P_ij using saved L_i
                S_ij = torch.matmul(Q_i, K_j.transpose(-1, -2)) * scale
                if is_causal and k_end > q_start:
                    q_idx = torch.arange(q_start, q_end, device=Q.device)[:, None]
                    k_idx = torch.arange(k_start, k_end, device=Q.device)[None, :]
                    S_ij = S_ij.masked_fill(q_idx < k_idx, float("-inf"))

                P_ij = torch.exp(S_ij - L_i)

                # Accumulate gradients
                dV[..., k_start:k_end, :] += torch.matmul(P_ij.transpose(-1, -2), dO_i)
                dP_ij = torch.matmul(dO_i, V_j.transpose(-1, -2))
                dS_ij = P_ij * (dP_ij - D_i)

                dQ[..., q_start:q_end, :] += torch.matmul(dS_ij, K_j) * scale
                dK[..., k_start:k_end, :] += torch.matmul(dS_ij.transpose(-1, -2), Q_i) * scale

        return dQ.to(orig_dtype), dK.to(orig_dtype), dV.to(orig_dtype), None, None, None
