"""Deterministic feature folding and shard-order-invariant gradient reduction."""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from typing import Mapping, Sequence

from trawler_reefer_align.empty_bay_mask.contracts import FEATURE_COUNT, MaskedHoldSample

from .contracts import (
    LoadAccumulatorShard,
    ReducedGradientBatch,
    ShardVersionMismatchError,
)


_DEC_PREC = 34
_ZERO = Decimal("0")


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _compute_digest(
    rule_version: str,
    keys: Sequence[tuple[str, str, str, int]],
    total_weight: Decimal,
    weighted_target_sum: Decimal,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(rule_version.encode("utf-8"))
    for key in sorted(keys):
        hasher.update(f"|{key[0]}:{key[1]}:{key[2]}:{key[3]}".encode("utf-8"))
    hasher.update(f"|w={total_weight.normalize()}|y={weighted_target_sum.normalize()}".encode("utf-8"))
    return hasher.hexdigest()[:16]


class ReeferLoadReducer:
    """Folds masked hold samples into associative high-precision regression shards."""

    def empty_shard(self, rule_version: str) -> LoadAccumulatorShard:
        """Create an identity shard with zero counts and zero sufficient statistics."""
        zero_vec = (_ZERO, _ZERO, _ZERO, _ZERO)
        zero_mat = (zero_vec, zero_vec, zero_vec, zero_vec)
        digest = _compute_digest(rule_version, (), _ZERO, _ZERO)
        return LoadAccumulatorShard(
            rule_version=rule_version,
            active_count=0,
            masked_count=0,
            total_weight=_ZERO,
            weighted_feat_sum=zero_vec,
            weighted_target_sum=_ZERO,
            cross_xx=zero_mat,
            cross_xy=zero_vec,
            target_sq_sum=_ZERO,
            canonical_keys=(),
            shard_digest=digest,
        )

    def fold_samples(
        self,
        samples: Sequence[MaskedHoldSample],
        rule_version: str,
        attenuation_map: Mapping[tuple[str, str, str, int], float] | None = None,
    ) -> LoadAccumulatorShard:
        """Fold masked samples into a deterministic sufficient-statistics shard."""
        ordered = sorted(samples, key=lambda s: s.canonical_key)
        active_count = 0
        masked_count = 0
        total_weight = _ZERO
        feat_sum = [_ZERO] * FEATURE_COUNT
        target_sum = _ZERO
        xx = [[_ZERO] * FEATURE_COUNT for _ in range(FEATURE_COUNT)]
        xy = [_ZERO] * FEATURE_COUNT
        yy = _ZERO
        keys: list[tuple[str, str, str, int]] = []

        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            for sample in ordered:
                if sample.rule_version != rule_version:
                    raise ShardVersionMismatchError(
                        f"sample {sample.canonical_key} carries rule_version "
                        f"{sample.rule_version!r}, expected {rule_version!r}"
                    )
                if not sample.is_active or sample.mask_value <= 0.0 or sample.weight <= 0.0:
                    masked_count += 1
                    continue

                atten = 1.0
                if attenuation_map is not None:
                    atten = float(attenuation_map.get(sample.canonical_key, 1.0))
                if atten <= 0.0:
                    masked_count += 1
                    continue

                w_dec = _to_dec(sample.weight) * _to_dec(sample.mask_value) * _to_dec(atten)
                y_dec = _to_dec(sample.target_kw)
                x_dec = [_to_dec(sample.features[idx]) for idx in range(FEATURE_COUNT)]

                active_count += 1
                keys.append(sample.canonical_key)
                total_weight += w_dec
                target_sum += w_dec * y_dec
                yy += w_dec * y_dec * y_dec

                for i in range(FEATURE_COUNT):
                    wx_i = w_dec * x_dec[i]
                    feat_sum[i] += wx_i
                    xy[i] += wx_i * y_dec
                    for j in range(FEATURE_COUNT):
                        xx[i][j] += wx_i * x_dec[j]

        sorted_keys = tuple(sorted(keys))
        digest = _compute_digest(rule_version, sorted_keys, total_weight, target_sum)
        return LoadAccumulatorShard(
            rule_version=rule_version,
            active_count=active_count,
            masked_count=masked_count,
            total_weight=total_weight,
            weighted_feat_sum=(feat_sum[0], feat_sum[1], feat_sum[2], feat_sum[3]),
            weighted_target_sum=target_sum,
            cross_xx=(
                (xx[0][0], xx[0][1], xx[0][2], xx[0][3]),
                (xx[1][0], xx[1][1], xx[1][2], xx[1][3]),
                (xx[2][0], xx[2][1], xx[2][2], xx[2][3]),
                (xx[3][0], xx[3][1], xx[3][2], xx[3][3]),
            ),
            cross_xy=(xy[0], xy[1], xy[2], xy[3]),
            target_sq_sum=yy,
            canonical_keys=sorted_keys,
            shard_digest=digest,
        )

    def merge_shards(self, shards: Sequence[LoadAccumulatorShard]) -> LoadAccumulatorShard:
        """Associatively combine vessel shards regardless of arrival order."""
        if not shards:
            raise ValueError("cannot merge an empty shard sequence")
        target_version = shards[0].rule_version
        for shard in shards[1:]:
            if shard.rule_version != target_version:
                raise ShardVersionMismatchError(
                    f"cannot merge shard version {shard.rule_version!r} into {target_version!r}"
                )

        active_count = 0
        masked_count = 0
        total_weight = _ZERO
        feat_sum = [_ZERO] * FEATURE_COUNT
        target_sum = _ZERO
        xx = [[_ZERO] * FEATURE_COUNT for _ in range(FEATURE_COUNT)]
        xy = [_ZERO] * FEATURE_COUNT
        yy = _ZERO
        merged_keys: list[tuple[str, str, str, int]] = []

        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            for shard in shards:
                active_count += shard.active_count
                masked_count += shard.masked_count
                total_weight += shard.total_weight
                target_sum += shard.weighted_target_sum
                yy += shard.target_sq_sum
                merged_keys.extend(shard.canonical_keys)
                for i in range(FEATURE_COUNT):
                    feat_sum[i] += shard.weighted_feat_sum[i]
                    xy[i] += shard.cross_xy[i]
                    for j in range(FEATURE_COUNT):
                        xx[i][j] += shard.cross_xx[i][j]

        sorted_keys = tuple(sorted(merged_keys))
        digest = _compute_digest(target_version, sorted_keys, total_weight, target_sum)
        return LoadAccumulatorShard(
            rule_version=target_version,
            active_count=active_count,
            masked_count=masked_count,
            total_weight=total_weight,
            weighted_feat_sum=(feat_sum[0], feat_sum[1], feat_sum[2], feat_sum[3]),
            weighted_target_sum=target_sum,
            cross_xx=(
                (xx[0][0], xx[0][1], xx[0][2], xx[0][3]),
                (xx[1][0], xx[1][1], xx[1][2], xx[1][3]),
                (xx[2][0], xx[2][1], xx[2][2], xx[2][3]),
                (xx[3][0], xx[3][1], xx[3][2], xx[3][3]),
            ),
            cross_xy=(xy[0], xy[1], xy[2], xy[3]),
            target_sq_sum=yy,
            canonical_keys=sorted_keys,
            shard_digest=digest,
        )

    def gradient_from_shard(
        self,
        shard: LoadAccumulatorShard,
        weights: tuple[float, float, float, float],
        bias: float,
    ) -> ReducedGradientBatch:
        """Evaluate exact weighted regression gradient and MSE from a reduced shard."""
        if shard.active_count == 0 or shard.total_weight <= _ZERO:
            return ReducedGradientBatch(
                rule_version=shard.rule_version,
                active_count=0,
                masked_count=shard.masked_count,
                total_weight=0.0,
                grad_weights=(0.0, 0.0, 0.0, 0.0),
                grad_bias=0.0,
                weighted_mse=0.0,
                shard_digest=shard.shard_digest,
            )

        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            w_vec = [_to_dec(weights[idx]) for idx in range(FEATURE_COUNT)]
            b_dec = _to_dec(bias)
            inv_w = Decimal("1") / shard.total_weight

            grad_w: list[Decimal] = []
            for i in range(FEATURE_COUNT):
                xx_w = sum(shard.cross_xx[i][j] * w_vec[j] for j in range(FEATURE_COUNT))
                raw_g = xx_w + b_dec * shard.weighted_feat_sum[i] - shard.cross_xy[i]
                grad_w.append(raw_g * inv_w)

            feat_w = sum(shard.weighted_feat_sum[j] * w_vec[j] for j in range(FEATURE_COUNT))
            grad_b = (feat_w + shard.total_weight * b_dec - shard.weighted_target_sum) * inv_w

            quad_w = sum(
                w_vec[i] * sum(shard.cross_xx[i][j] * w_vec[j] for j in range(FEATURE_COUNT))
                for i in range(FEATURE_COUNT)
            )
            cross_wy = sum(w_vec[i] * shard.cross_xy[i] for i in range(FEATURE_COUNT))
            sse = (
                quad_w
                + Decimal("2") * b_dec * feat_w
                + shard.total_weight * b_dec * b_dec
                - Decimal("2") * cross_wy
                - Decimal("2") * b_dec * shard.weighted_target_sum
                + shard.target_sq_sum
            )
            mse = max(_ZERO, sse * inv_w)

        return ReducedGradientBatch(
            rule_version=shard.rule_version,
            active_count=shard.active_count,
            masked_count=shard.masked_count,
            total_weight=float(shard.total_weight),
            grad_weights=(float(grad_w[0]), float(grad_w[1]), float(grad_w[2]), float(grad_w[3])),
            grad_bias=float(grad_b),
            weighted_mse=float(mse),
            shard_digest=shard.shard_digest,
        )
