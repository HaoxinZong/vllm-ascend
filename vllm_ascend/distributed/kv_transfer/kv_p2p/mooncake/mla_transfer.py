# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Address dense MLA components without requiring identical P/D cache layouts."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class _MLAComponent:
    base_addr: int
    block_stride: int
    token_stride: int
    token_bytes: int
    offset: int = 0


@dataclass(frozen=True)
class MLACacheTransferLayout:
    num_tokens: int
    components: tuple[_MLAComponent, _MLAComponent]

    @classmethod
    def from_metadata(
        cls,
        base_addrs: list[int],
        block_strides: list[int],
        block_lens: list[int],
        block_shapes: list[tuple[int, ...]],
        component_sizes: tuple[int, int],
        element_size: int,
    ) -> "MLACacheTransferLayout":
        """Decode split, token-major fused, or component-major dense MLA pages.

        Component-major pages are published as one flat descriptor by the
        registration code. A three-dimensional descriptor is token-major;
        two descriptors represent independently allocated NoPE/RoPE tensors.
        Padding after a page's payload is never copied into another layout.
        """
        count = len(base_addrs)
        if count not in (1, 2) or not count == len(block_strides) == len(block_lens) == len(block_shapes):
            raise ValueError("Mooncake dense MLA layout has inconsistent tensor metadata")
        if element_size != 2 or any(size <= 0 for size in component_sizes):
            raise ValueError("Mooncake dense MLA layout requires two positive FP16/BF16 component sizes")
        for base, stride, length, shape in zip(base_addrs, block_strides, block_lens, block_shapes):
            if (
                base <= 0
                or not shape
                or any(dim <= 0 for dim in shape)
                or not 0 < prod(shape) * element_size <= length <= stride
            ):
                raise ValueError("Mooncake dense MLA layout has an invalid shape, length, or stride")

        nope_size, rope_size = component_sizes
        nope_bytes, rope_bytes = nope_size * element_size, rope_size * element_size
        if count == 2:
            nope_shape, rope_shape = block_shapes
            if (
                len(nope_shape) != 3
                or len(rope_shape) != 3
                or nope_shape[0] != rope_shape[0]
                or nope_shape[1:] != (1, nope_size)
                or rope_shape[1:] != (1, rope_size)
            ):
                raise ValueError("Mooncake split MLA layout requires matching single-head NoPE/RoPE token rows")
            return cls(
                nope_shape[0],
                (
                    _MLAComponent(base_addrs[0], block_strides[0], nope_bytes, nope_bytes),
                    _MLAComponent(base_addrs[1], block_strides[1], rope_bytes, rope_bytes),
                ),
            )

        shape = block_shapes[0]
        if len(shape) == 3 and shape[1:] == (1, nope_size + rope_size):
            token_stride = nope_bytes + rope_bytes
            return cls(
                shape[0],
                (
                    _MLAComponent(base_addrs[0], block_strides[0], token_stride, nope_bytes),
                    _MLAComponent(base_addrs[0], block_strides[0], token_stride, rope_bytes, nope_bytes),
                ),
            )
        if len(shape) == 1 and shape[0] % (nope_size + rope_size) == 0:
            num_tokens = shape[0] // (nope_size + rope_size)
            return cls(
                num_tokens,
                (
                    _MLAComponent(base_addrs[0], block_strides[0], nope_bytes, nope_bytes),
                    _MLAComponent(base_addrs[0], block_strides[0], rope_bytes, rope_bytes, num_tokens * nope_bytes),
                ),
            )
        raise ValueError("Mooncake does not recognize the dense MLA cache layout")

    def append_transfer_addresses(
        self,
        remote: "MLACacheTransferLayout",
        local_block_ids: list[int],
        remote_block_ids: list[int],
        src_list: list[int],
        dst_list: list[int],
        length_list: list[int],
    ) -> None:
        """Append local READ destinations and remote sources in their final layout."""
        if self.num_tokens != remote.num_tokens or len(local_block_ids) != len(remote_block_ids):
            raise ValueError("Mooncake dense MLA token/block counts differ across P/D layouts")
        if any(block_id < 0 for block_id in (*local_block_ids, *remote_block_ids)):
            raise ValueError("Mooncake dense MLA block IDs must be nonnegative")
        if any(local.token_bytes != source.token_bytes for local, source in zip(self.components, remote.components)):
            raise ValueError("Mooncake dense MLA component widths differ across P/D layouts")

        for local_id, remote_id in zip(local_block_ids, remote_block_ids):
            for local, source in zip(self.components, remote.components):
                local_addr = local.base_addr + local_id * local.block_stride + local.offset
                remote_addr = source.base_addr + remote_id * source.block_stride + source.offset
                if local.token_stride == source.token_stride == local.token_bytes:
                    src_list.append(local_addr)
                    dst_list.append(remote_addr)
                    length_list.append(self.num_tokens * local.token_bytes)
                else:
                    for token in range(self.num_tokens):
                        src_list.append(local_addr + token * local.token_stride)
                        dst_list.append(remote_addr + token * source.token_stride)
                        length_list.append(local.token_bytes)
