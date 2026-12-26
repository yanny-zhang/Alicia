from enum import IntEnum

GENOTYPES = ["0/0", "1/1", "0/1", "1/2"]


class Genotype(IntEnum):
    homo_reference = 0  # 0/0
    homo_variant = 1  # 1/1
    hetero_variant = 2  # 0/1 OR (1/2 for genotype task)
    hetero_variant_multi = 3  # 1/2
