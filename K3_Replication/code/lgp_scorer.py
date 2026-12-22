"""
Tensorized LGP scorer and population operators.

Supports 3 / 7 / 9 / 10 feature variants with unified OUTPUT protection:
- non-terminal instructions may only write scratch registers
- the terminal instruction must write the OUTPUT register
- the 10D line keeps a fixed 24-slot shape and evolves effective length via a
  canonical body NOP tail
"""

from typing import List, Optional, Set, Union

import torch

# Operator encoding
OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_SAFE_DIV = 3
OP_MAX = 4
OP_MIN = 5
NUM_OPS = 6

OP_NAMES = {
    OP_ADD: "ADD",
    OP_SUB: "SUB",
    OP_MUL: "MUL",
    OP_SAFE_DIV: "SAFE_DIV",
    OP_MAX: "MAX",
    OP_MIN: "MIN",
}

LGP_DIM_CONFIGS = {
    3: {"num_features": 3, "num_registers": 16, "seq_len": 8, "output_reg": 15},
    7: {"num_features": 7, "num_registers": 21, "seq_len": 10, "output_reg": 20},
    9: {"num_features": 9, "num_registers": 22, "seq_len": 12, "output_reg": 21},
    10: {"num_features": 10, "num_registers": 24, "seq_len": 24, "output_reg": 23},
}

_ALL_FEATURE_NAMES = [
    "photo_ratio",
    "precision_gap",
    "energy_ratio",
    "curr_view_gain",
    "dead_return_ratio",
    "repeat_ratio",
    "coverage_velocity",
    "centroid_drift",
    "zero_gain_ratio",
    "finished_return",
]


def get_feature_names(num_features: int) -> List[str]:
    return _ALL_FEATURE_NAMES[:num_features]


NUM_FEATURES = 10
NUM_REGISTERS = 24
LGP_SEQ_LEN = 24
LGP_FEATURE_NAMES = _ALL_FEATURE_NAMES[:]


def _uses_effective_length_tail(num_features: int) -> bool:
    return int(num_features) == 10


def _tail_nop_reg(num_features: int, num_registers: int) -> int:
    output_reg = num_registers - 1
    if _uses_effective_length_tail(num_features):
        return output_reg - 1
    return min(num_features, output_reg - 1)


def _max_active_dst(num_features: int, num_registers: int) -> int:
    output_reg = num_registers - 1
    if _uses_effective_length_tail(num_features):
        return max(num_features, output_reg - 2)
    return output_reg - 1


def _canonical_nop_instruction(
    num_features: int,
    num_registers: int,
    *,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    nop_reg = _tail_nop_reg(num_features, num_registers)
    return torch.tensor([OP_ADD, nop_reg, nop_reg, nop_reg], dtype=torch.long, device=device)


def _is_canonical_nop_instruction(
    instruction: torch.Tensor,
    num_features: int,
    num_registers: int,
) -> bool:
    return is_canonical_nop_instruction(
        int(instruction[0].item()),
        int(instruction[1].item()),
        int(instruction[2].item()),
        int(instruction[3].item()),
        num_features=num_features,
        num_registers=num_registers,
    )


def is_canonical_nop_instruction(
    op: int,
    s1: int,
    s2: int,
    dst: int,
    *,
    num_features: int,
    num_registers: Optional[int] = None,
) -> bool:
    if num_registers is None:
        cfg = LGP_DIM_CONFIGS.get(int(num_features))
        if cfg is None:
            raise ValueError(f"Unsupported num_features={num_features}, must be 3/7/9/10")
        num_registers = int(cfg["num_registers"])
    nop_reg = _tail_nop_reg(num_features, num_registers)
    return bool(
        int(op) == OP_ADD
        and int(s1) == nop_reg
        and int(s2) == nop_reg
        and int(dst) == nop_reg
    )


def _random_active_instructions(
    count: int,
    num_features: int,
    num_registers: int,
    *,
    device: str = "cpu",
) -> torch.Tensor:
    if count <= 0:
        return torch.zeros((0, 4), dtype=torch.long, device=device)

    max_active_dst = _max_active_dst(num_features, num_registers)
    instructions = torch.zeros(count, 4, dtype=torch.long, device=device)
    instructions[:, 0] = torch.randint(0, NUM_OPS, (count,), device=device)
    instructions[:, 1] = torch.randint(0, num_registers, (count,), device=device)
    instructions[:, 2] = torch.randint(0, num_registers, (count,), device=device)
    instructions[:, 3] = torch.randint(num_features, max_active_dst + 1, (count,), device=device)
    return instructions


def _compact_effective_body(
    body: torch.Tensor,
    num_features: int,
    num_registers: int,
) -> torch.Tensor:
    if not _uses_effective_length_tail(num_features) or body.numel() == 0:
        return body

    pop_size, body_len, _ = body.shape
    compacted = body.clone()
    nop_row = _canonical_nop_instruction(num_features, num_registers, device=body.device)
    max_active_dst = _max_active_dst(num_features, num_registers)

    for prog_idx in range(pop_size):
        rows = body[prog_idx].clone()
        keep_mask = torch.tensor(
            [
                not _is_canonical_nop_instruction(rows[row_idx], num_features, num_registers)
                for row_idx in range(body_len)
            ],
            dtype=torch.bool,
            device=body.device,
        )
        active_rows = rows[keep_mask]
        if active_rows.numel() > 0:
            active_rows = active_rows.clone()
            active_rows[:, 3] = torch.clamp(active_rows[:, 3], num_features, max_active_dst)

        compacted[prog_idx] = nop_row.expand(body_len, -1).clone()
        active_len = min(body_len, active_rows.shape[0])
        if active_len > 0:
            compacted[prog_idx, :active_len] = active_rows[:active_len]

    return compacted


def _effective_body_length(
    program: torch.Tensor,
    num_features: int,
    num_registers: int,
) -> int:
    if program.shape[0] <= 1:
        return 0

    body = program[:-1]
    if not _uses_effective_length_tail(num_features):
        return body.shape[0]

    active_count = 0
    for row_idx in range(body.shape[0]):
        if _is_canonical_nop_instruction(body[row_idx], num_features, num_registers):
            break
        active_count += 1
    return active_count


class TensorizedLGPScorer:
    """GPU-friendly tensorized LGP executor."""

    def __init__(
        self,
        num_registers: int = NUM_REGISTERS,
        num_features: int = NUM_FEATURES,
        device: str = "cpu",
    ):
        self.num_registers = num_registers
        self.num_features = num_features
        self.device = device
        assert num_features <= num_registers

    def execute(
        self,
        features: torch.Tensor,
        program: torch.Tensor,
    ) -> torch.Tensor:
        assert program.dtype == torch.long
        assert program.dim() == 2 and program.shape[1] == 4
        assert features.shape[1] == self.num_features

        batch_size = features.shape[0]
        seq_len = program.shape[0]

        safe_op = torch.clamp(program[:, 0], 0, NUM_OPS - 1)
        safe_src1 = torch.clamp(program[:, 1], 0, self.num_registers - 1)
        safe_src2 = torch.clamp(program[:, 2], 0, self.num_registers - 1)
        output_reg = self.num_registers - 1
        safe_dst = torch.clamp(program[:, 3], self.num_features, output_reg)
        if seq_len == 1:
            safe_dst = safe_dst.clone()
            safe_dst[0] = output_reg
        else:
            safe_dst = safe_dst.clone()
            safe_dst[:-1] = torch.clamp(safe_dst[:-1], self.num_features, output_reg - 1)
            safe_dst[-1] = output_reg

        regs = torch.zeros(
            batch_size,
            self.num_registers,
            dtype=torch.float32,
            device=self.device,
        )
        regs[:, :self.num_features] = features

        _op_add = torch.tensor(OP_ADD, dtype=torch.long, device=self.device)
        _op_sub = torch.tensor(OP_SUB, dtype=torch.long, device=self.device)
        _op_mul = torch.tensor(OP_MUL, dtype=torch.long, device=self.device)
        _op_div = torch.tensor(OP_SAFE_DIV, dtype=torch.long, device=self.device)
        _op_max = torch.tensor(OP_MAX, dtype=torch.long, device=self.device)

        for i in range(seq_len):
            op_t = safe_op[i]
            src1_idx = int(safe_src1[i].item())
            src2_idx = int(safe_src2[i].item())
            dst_idx = int(safe_dst[i].item())

            val1 = regs[:, src1_idx]
            val2 = regs[:, src2_idx]

            r_add = val1 + val2
            r_sub = val1 - val2
            r_mul = val1 * val2
            r_div = val1 / (torch.abs(val2) + 1e-6)
            r_max = torch.maximum(val1, val2)
            r_min = torch.minimum(val1, val2)

            out = torch.where(
                op_t == _op_add,
                r_add,
                torch.where(
                    op_t == _op_sub,
                    r_sub,
                    torch.where(
                        op_t == _op_mul,
                        r_mul,
                        torch.where(
                            op_t == _op_div,
                            r_div,
                            torch.where(op_t == _op_max, r_max, r_min),
                        ),
                    ),
                ),
            )

            out = torch.nan_to_num(out, nan=0.0, posinf=100.0, neginf=-100.0)
            out = torch.clamp(out, -1000.0, 1000.0)
            regs[:, dst_idx] = out

        return regs[:, -1]


def decode_program_to_str(
    program: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    num_registers: int = NUM_REGISTERS,
) -> str:
    if feature_names is None:
        feature_names = LGP_FEATURE_NAMES

    def _reg_name(idx: int) -> str:
        if idx < len(feature_names):
            return feature_names[idx]
        return f"R{idx}"

    lines = [f"LGP Program ({program.shape[0]} instr, {num_registers} regs):"]
    lines.append("-" * 55)
    for i in range(program.shape[0]):
        op = int(program[i, 0].item())
        s1 = int(program[i, 1].item())
        s2 = int(program[i, 2].item())
        dst = int(program[i, 3].item())
        op_name = "NOP" if _is_canonical_nop_instruction(program[i], len(feature_names), num_registers) else OP_NAMES.get(op, f"OP_{op}")
        lines.append(
            f"  [{i:2d}]  {_reg_name(dst):>16s} = "
            f"{op_name}({_reg_name(s1)}, {_reg_name(s2)})"
        )
    lines.append("-" * 55)
    lines.append(f"  OUTPUT <- {_reg_name(num_registers - 1)}")
    return "\n".join(lines)


def make_smoke_test_program_3d(device: str = "cpu") -> torch.Tensor:
    program = torch.tensor(
        [
            [0, 0, 1, 9],
            [0, 9, 2, 9],
            [1, 3, 9, 10],
            [0, 10, 3, 10],
            [0, 10, 3, 11],
            [0, 11, 3, 12],
            [0, 12, 3, 13],
            [0, 10, 3, 15],
        ],
        dtype=torch.long,
        device=device,
    )
    return program


def make_smoke_test_program_7d(device: str = "cpu") -> torch.Tensor:
    program = torch.tensor(
        [
            [0, 0, 1, 14],
            [0, 14, 2, 14],
            [1, 7, 14, 15],
            [0, 15, 3, 15],
            [1, 15, 4, 15],
            [1, 15, 5, 15],
            [1, 15, 6, 16],
            [0, 16, 7, 17],
            [0, 17, 7, 18],
            [0, 16, 7, 20],
        ],
        dtype=torch.long,
        device=device,
    )
    return program


def make_smoke_test_program_9d(device: str = "cpu") -> torch.Tensor:
    program = torch.tensor(
        [
            [0, 0, 1, 16],
            [0, 16, 2, 16],
            [1, 9, 16, 17],
            [0, 17, 3, 17],
            [1, 17, 4, 17],
            [1, 17, 5, 17],
            [1, 17, 7, 17],
            [1, 17, 8, 17],
            [0, 17, 9, 20],
            [0, 20, 9, 19],
            [0, 19, 9, 18],
            [0, 17, 9, 21],
        ],
        dtype=torch.long,
        device=device,
    )
    return program


def make_human_prior_program_10d(device: str = "cpu") -> torch.Tensor:
    cfg = LGP_DIM_CONFIGS[10]
    seq_len = cfg["seq_len"]
    output_reg = cfg["output_reg"]
    nop_row = _canonical_nop_instruction(10, cfg["num_registers"], device=device)

    program = nop_row.expand(seq_len, -1).clone()
    active_rows = torch.tensor(
        [
            [OP_ADD, 3, 3, 10],
            [OP_ADD, 10, 3, 10],
            [OP_ADD, 10, 3, 10],
            [OP_ADD, 10, 3, 10],
            [OP_ADD, 10, 3, 10],
            [OP_ADD, 4, 4, 11],
            [OP_ADD, 11, 5, 11],
            [OP_ADD, 11, 5, 11],
            [OP_ADD, 11, 8, 11],
            [OP_ADD, 11, 8, 11],
            [OP_ADD, 11, 2, 11],
            [OP_ADD, 11, 1, 11],
            [OP_ADD, 11, 7, 11],
            [OP_ADD, 11, 0, 11],
            [OP_ADD, 9, 9, 12],
            [OP_SUB, 10, 11, 13],
            [OP_ADD, 13, 12, 13],
        ],
        dtype=torch.long,
        device=device,
    )
    program[:active_rows.shape[0]] = active_rows
    program[-1] = torch.tensor([OP_ADD, 13, 3, output_reg], dtype=torch.long, device=device)
    return program


def make_smoke_test_program_10d(device: str = "cpu") -> torch.Tensor:
    return make_human_prior_program_10d(device=device)


def make_smoke_test_program(device: str = "cpu", num_features: int = 10) -> torch.Tensor:
    if num_features == 3:
        return make_smoke_test_program_3d(device)
    if num_features == 7:
        return make_smoke_test_program_7d(device)
    if num_features == 10:
        return make_smoke_test_program_10d(device)
    return make_smoke_test_program_9d(device)


def repair_program_population(
    programs: torch.Tensor,
    num_features: int = NUM_FEATURES,
    num_registers: int = NUM_REGISTERS,
) -> torch.Tensor:
    output_reg = num_registers - 1
    repaired = programs.clone()

    repaired[:, :, 0] = torch.clamp(repaired[:, :, 0], 0, NUM_OPS - 1)
    repaired[:, :, 1] = torch.clamp(repaired[:, :, 1], 0, num_registers - 1)
    repaired[:, :, 2] = torch.clamp(repaired[:, :, 2], 0, num_registers - 1)
    if repaired.shape[1] > 1:
        if _uses_effective_length_tail(num_features):
            repaired[:, :-1] = _compact_effective_body(repaired[:, :-1], num_features, num_registers)
        else:
            repaired[:, :-1, 3] = torch.clamp(
                repaired[:, :-1, 3],
                num_features,
                _max_active_dst(num_features, num_registers),
            )
    repaired[:, -1, 3] = output_reg

    return repaired


def init_lgp_population(
    pop_size: int,
    seq_len: int = LGP_SEQ_LEN,
    seed_program: Optional[torch.Tensor] = None,
    num_features: int = NUM_FEATURES,
    num_registers: int = NUM_REGISTERS,
    device: str = "cpu",
) -> torch.Tensor:
    output_reg = num_registers - 1
    programs = torch.zeros(pop_size, seq_len, 4, dtype=torch.long, device=device)

    programs[:, :, 0] = torch.randint(0, NUM_OPS, (pop_size, seq_len), device=device)
    programs[:, :, 1] = torch.randint(0, num_registers, (pop_size, seq_len), device=device)
    programs[:, :, 2] = torch.randint(0, num_registers, (pop_size, seq_len), device=device)
    programs[:, :, 3] = torch.randint(
        num_features,
        _max_active_dst(num_features, num_registers) + 1,
        (pop_size, seq_len),
        device=device,
    )
    programs[:, -1, 3] = output_reg

    if _uses_effective_length_tail(num_features) and seq_len > 1:
        body_len = seq_len - 1
        nop_row = _canonical_nop_instruction(num_features, num_registers, device=device)
        min_len = min(body_len, max(4, body_len // 3))
        lengths = torch.randint(min_len, body_len + 1, (pop_size,), device=device)
        for prog_idx in range(pop_size):
            effective_len = int(lengths[prog_idx].item())
            if effective_len < body_len:
                programs[prog_idx, effective_len:-1] = nop_row

    if seed_program is not None:
        seed = seed_program.to(device=device, dtype=torch.long)
        seq_copy_len = min(seed.shape[0], seq_len)
        programs[0, :seq_copy_len] = seed[:seq_copy_len]
        if seq_copy_len < seq_len:
            if _uses_effective_length_tail(num_features):
                nop_row = _canonical_nop_instruction(num_features, num_registers, device=device)
                if seq_copy_len < seq_len - 1:
                    programs[0, seq_copy_len:-1] = nop_row
                programs[0, -1, 3] = output_reg
            else:
                nop_dst = min(num_features + 1, output_reg - 1)
                programs[0, seq_copy_len:, 0] = OP_ADD
                programs[0, seq_copy_len:, 1] = min(num_features, num_registers - 1)
                programs[0, seq_copy_len:, 2] = min(num_features, num_registers - 1)
                programs[0, seq_copy_len:, 3] = nop_dst

    return repair_program_population(programs, num_features, num_registers)


def lgp_crossover(
    parents1: torch.Tensor,
    parents2: torch.Tensor,
    num_features: int = NUM_FEATURES,
    num_registers: int = NUM_REGISTERS,
    device: str = "cpu",
) -> torch.Tensor:
    n, seq_len, _ = parents1.shape
    cut = torch.randint(1, max(2, seq_len), (n,), device=device).view(n, 1, 1)
    idx = torch.arange(seq_len, device=device).view(1, -1, 1)
    children = torch.where(idx < cut, parents1, parents2)
    return repair_program_population(children, num_features, num_registers)


def lgp_mutation(
    programs: torch.Tensor,
    mutation_rate: float = 0.15,
    num_features: int = NUM_FEATURES,
    num_registers: int = NUM_REGISTERS,
    device: str = "cpu",
) -> torch.Tensor:
    output_reg = num_registers - 1
    n, seq_len, _ = programs.shape
    mutated = programs.clone()

    if _uses_effective_length_tail(num_features) and seq_len > 1:
        body_len = seq_len - 1
        max_active_dst = _max_active_dst(num_features, num_registers)
        nop_row = _canonical_nop_instruction(num_features, num_registers, device=device)
        length_step = max(1, min(4, int(round(max(0.05, mutation_rate) * body_len * 0.5))))

        for prog_idx in range(n):
            program = mutated[prog_idx]
            old_len = _effective_body_length(program, num_features, num_registers)
            new_len = old_len
            if torch.rand(1, device=device).item() < min(0.95, 0.30 + mutation_rate):
                delta = int(torch.randint(-length_step, length_step + 1, (1,), device=device).item())
                if delta == 0:
                    delta = 1 if torch.rand(1, device=device).item() < 0.5 else -1
                new_len = max(1, min(body_len, old_len + delta))

            active_len = max(0, min(old_len, new_len))
            if active_len > 0:
                mask = torch.rand(active_len, 4, device=device) < mutation_rate
                rand_rows = _random_active_instructions(
                    active_len,
                    num_features,
                    num_registers,
                    device=device,
                )
                body_slice = program[:active_len].clone()
                body_slice[:, 0] = torch.where(mask[:, 0], rand_rows[:, 0], body_slice[:, 0])
                body_slice[:, 1] = torch.where(mask[:, 1], rand_rows[:, 1], body_slice[:, 1])
                body_slice[:, 2] = torch.where(mask[:, 2], rand_rows[:, 2], body_slice[:, 2])
                body_slice[:, 3] = torch.where(mask[:, 3], rand_rows[:, 3], body_slice[:, 3])
                body_slice[:, 3] = torch.clamp(body_slice[:, 3], num_features, max_active_dst)
                program[:active_len] = body_slice

            if new_len > old_len:
                program[old_len:new_len] = _random_active_instructions(
                    new_len - old_len,
                    num_features,
                    num_registers,
                    device=device,
                )

            if new_len < body_len:
                program[new_len:-1] = nop_row

            final_mask = torch.rand(3, device=device) < mutation_rate
            if bool(final_mask[0].item()):
                program[-1, 0] = torch.randint(0, NUM_OPS, (1,), device=device).item()
            if bool(final_mask[1].item()):
                program[-1, 1] = torch.randint(0, num_registers, (1,), device=device).item()
            if bool(final_mask[2].item()):
                program[-1, 2] = torch.randint(0, num_registers, (1,), device=device).item()
            program[-1, 3] = output_reg

        return repair_program_population(mutated, num_features, num_registers)

    mask = torch.rand(n, seq_len, 4, device=device) < mutation_rate

    rand_op = torch.randint(0, NUM_OPS, (n, seq_len), device=device)
    rand_src1 = torch.randint(0, num_registers, (n, seq_len), device=device)
    rand_src2 = torch.randint(0, num_registers, (n, seq_len), device=device)
    rand_dst = torch.randint(num_features, output_reg, (n, seq_len), device=device)

    mutated[:, :, 0] = torch.where(mask[:, :, 0], rand_op, mutated[:, :, 0])
    mutated[:, :, 1] = torch.where(mask[:, :, 1], rand_src1, mutated[:, :, 1])
    mutated[:, :, 2] = torch.where(mask[:, :, 2], rand_src2, mutated[:, :, 2])
    mutated[:, :, 3] = torch.where(mask[:, :, 3], rand_dst, mutated[:, :, 3])

    return repair_program_population(mutated, num_features, num_registers)


def assert_output_protection(population: torch.Tensor, num_registers: int):
    output_reg = num_registers - 1
    assert (population[:, :-1, 3] < output_reg).all(), "Non-terminal instruction writes OUTPUT"
    assert (population[:, -1, 3] == output_reg).all(), "Final instruction does not write OUTPUT"


def get_dependent_feature_indices(
    program: torch.Tensor,
    num_features: int,
    num_registers: int,
) -> Set[int]:
    output_reg = num_registers - 1
    needed_regs = {output_reg}

    safe_program = program.to(dtype=torch.long)
    safe_src1 = torch.clamp(safe_program[:, 1], 0, num_registers - 1)
    safe_src2 = torch.clamp(safe_program[:, 2], 0, num_registers - 1)
    safe_dst = torch.clamp(safe_program[:, 3], num_features, output_reg)

    for idx in range(safe_program.shape[0] - 1, -1, -1):
        dst = int(safe_dst[idx].item())
        if dst not in needed_regs:
            continue

        needed_regs.remove(dst)
        needed_regs.add(int(safe_src1[idx].item()))
        needed_regs.add(int(safe_src2[idx].item()))

    return {reg for reg in needed_regs if 0 <= reg < num_features}


def count_dependent_features(
    program: torch.Tensor,
    num_features: int,
    num_registers: int,
) -> int:
    return len(get_dependent_feature_indices(program, num_features, num_registers))


def semantic_variance(
    program: torch.Tensor,
    num_features: int,
    num_registers: int,
    device,
) -> float:
    scorer = TensorizedLGPScorer(
        num_registers=num_registers,
        num_features=num_features,
        device=device,
    )
    fake_features = torch.rand(64, num_features, device=device)
    scores = scorer.execute(fake_features, program.to(device=device, dtype=torch.long))
    return float(torch.var(scores, unbiased=False).item())
