from enum import IntEnum

GT21_LABELS = [
    "AA",
    "AC",
    "AG",
    "AT",
    "CC",
    "CG",
    "CT",
    "GG",
    "GT",
    "TT",
    "DelDel",
    "ADel",
    "CDel",
    "GDel",
    "TDel",
    "InsIns",
    "AIns",
    "CIns",
    "GIns",
    "TIns",
    "InsDel",
]
GT21_LABELS_MAP = dict(zip(GT21_LABELS, range(0, 21)))


class GT21_Type(IntEnum):
    AA = 0
    AC = 1
    AG = 2
    AT = 3
    CC = 4
    CG = 5
    CT = 6
    GG = 7
    GT = 8
    TT = 9
    DelDel = 10
    ADel = 11
    CDel = 12
    GDel = 13
    TDel = 14
    InsIns = 15
    AIns = 16
    CIns = 17
    GIns = 18
    TIns = 19
    InsDel = 20


HOMO_SNP_GT21 = [GT21_Type.AA, GT21_Type.CC, GT21_Type.GG, GT21_Type.TT]
HOMO_SNP_LABELS = [GT21_LABELS[gt21_enum] for gt21_enum in HOMO_SNP_GT21]

HETERO_SNP_GT21 = [
    GT21_Type.AC,
    GT21_Type.AG,
    GT21_Type.AT,
    GT21_Type.CG,
    GT21_Type.CT,
    GT21_Type.GT,
]
HETERO_SNP_LABELS = [GT21_LABELS[gt21_enum] for gt21_enum in HETERO_SNP_GT21]
