import math
import torch
import triton
import triton.language as tl


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    IS_CAUSAL: tl.constexpr,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        base=O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    m_i = tl.full([Q_TILE_SIZE], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([Q_TILE_SIZE], dtype=tl.float32)
    acc = tl.zeros([Q_TILE_SIZE, D], dtype=tl.float32)

    q_offsets = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

    num_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
    if IS_CAUSAL:
        max_q_idx = (query_tile_index + 1) * Q_TILE_SIZE
        num_k_tiles = tl.minimum(num_k_tiles, tl.cdiv(max_q_idx, K_TILE_SIZE))

    for k_tile_index in range(num_k_tiles):
        k = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale

        k_offsets = k_tile_index * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        s = tl.where(k_offsets[None, :] < N_KEYS, s, float("-inf"))

        if IS_CAUSAL:
            causal_mask = q_offsets[:, None] >= k_offsets[None, :]
            s = tl.where(causal_mask, s, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(s - m_ij[:, None])

        l_i = alpha * l_i + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    acc = acc / l_i[:, None]
    l_final = m_i + tl.log(l_i)

    tl.store(O_block_ptr, acc.to(O_ptr.dtype.element_ty), boundary_check=(0,))
    tl.store(L_block_ptr, l_final, boundary_check=(0,))


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        orig_dtype = Q.dtype
        *batch_dims, N_q, d = Q.shape
        N_k = K.shape[-2]

        Q_flat = Q.reshape(-1, N_q, d).contiguous()
        K_flat = K.reshape(-1, N_k, d).contiguous()
        V_flat = V.reshape(-1, N_k, d).contiguous()
        B_flat = Q_flat.shape[0]

        O_flat = torch.empty_like(Q_flat)
        L_flat = torch.empty((B_flat, N_q), device=Q.device, dtype=torch.float32)

        Q_TILE_SIZE = 32
        K_TILE_SIZE = 32
        scale = 1.0 / math.sqrt(d)

        grid = (triton.cdiv(N_q, Q_TILE_SIZE), B_flat)

        flash_fwd_kernel[grid](
            Q_flat, K_flat, V_flat,
            O_flat, L_flat,
            Q_flat.stride(0), Q_flat.stride(1), Q_flat.stride(2),
            K_flat.stride(0), K_flat.stride(1), K_flat.stride(2),
            V_flat.stride(0), V_flat.stride(1), V_flat.stride(2),
            O_flat.stride(0), O_flat.stride(1), O_flat.stride(2),
            L_flat.stride(0), L_flat.stride(1),
            N_q, N_k,
            scale,
            IS_CAUSAL=is_causal,
            D=d,
            Q_TILE_SIZE=Q_TILE_SIZE,
            K_TILE_SIZE=K_TILE_SIZE,
        )

        O = O_flat.reshape(*batch_dims, N_q, d)
        L = L_flat.reshape(*batch_dims, N_q)

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return O.to(orig_dtype)

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, O, L = ctx.saved_tensors
        is_causal = ctx.is_causal
        scale = ctx.scale
        orig_dtype = Q.dtype

        Qf, Kf, Vf, Of, dOf = Q.float(), K.float(), V.float(), O.float(), dO.float()
        N_q, N_k = Q.shape[-2], K.shape[-2]

        D = (Of * dOf).sum(dim=-1, keepdim=True)
        S = torch.matmul(Qf, Kf.transpose(-1, -2)) * scale

        if is_causal:
            q_idx = torch.arange(N_q, device=Q.device)[:, None]
            k_idx = torch.arange(N_k, device=Q.device)[None, :]
            S = S.masked_fill(q_idx < k_idx, float("-inf"))

        P = torch.exp(S - L.unsqueeze(-1))

        dV = torch.matmul(P.transpose(-1, -2), dOf)
        dP = torch.matmul(dOf, Vf.transpose(-1, -2))
        dS = P * (dP - D)
        dQ = torch.matmul(dS, Kf) * scale
        dK = torch.matmul(dS.transpose(-1, -2), Qf) * scale

        return dQ.to(orig_dtype), dK.to(orig_dtype), dV.to(orig_dtype), None
