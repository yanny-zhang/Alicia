# BSD 3-Clause License
#
# Copyright 2023 The University of Hong Kong, Department of Computer Science
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Reconstruct alleles and format VCF records from GT21 and genotype scores."""

from math import e, log

import numpy as np

from .genotype import GENOTYPES, Genotype
from .gt21 import (
    GT21_LABELS_MAP,
    HETERO_SNP_GT21,
    HETERO_SNP_LABELS,
    HOMO_SNP_GT21,
    HOMO_SNP_LABELS,
    GT21_Type,
)

ACGT = "ACGT"
Phred_Trans = -10 * log(e, 10)
MAX_LENGTH = 16


def convert_iupac_to_n(string):
    return "".join(base if base in "ACGTN,." else "N" for base in string)


def homo_SNP_bases_from(homo_SNP_probabilities):
    output_bases = HOMO_SNP_LABELS[np.argmax(homo_SNP_probabilities)]
    return (output_bases[0], output_bases[1])


def hetero_SNP_bases_from(hetero_SNP_probabilities):
    output_bases = HETERO_SNP_LABELS[np.argmax(hetero_SNP_probabilities)]
    return (output_bases[0], output_bases[1])


def indel_bases(evidence, kind, multiple=False):
    """Choose the best-supported allele(s), preserving the original tie order.

    Insertions include the anchor and deletions exclude it in the input.
    The 16-base limit therefore admits insertions up to 15 and deletions up to 16.
    """
    candidates = {
        k[1:]: n
        for k, n in evidence.items()
        if k.startswith(kind) and 1 <= len(k) - 1 <= MAX_LENGTH
    }
    if not multiple:
        return max(candidates, key=candidates.get, default="")
    pair = sorted(candidates, key=candidates.get)[::-1][:2]
    if kind == "D" and len(pair) == 2 and len(pair[0]) <= len(pair[1]):
        pair.reverse()
    return pair


def quality_score_from(probability):
    """Convert the joint probability to a nonnegative quality score."""
    p = probability
    tmp = max(Phred_Trans * log((1.0 - p + 1e-10) / (p + 1e-10)) + 10, 0)
    return float(round(tmp, 2))


def find_alt_base(alt_info_dict, alternate_base=None):
    max_depth_gap = 9
    sorted_alt_bases = sorted(
        [(alt_base[1], count) for (alt_base, count) in alt_info_dict.items() if alt_base[0] == "X"],
        key=lambda x: x[1],
        reverse=True,
    )
    alt_count = [item[1] for item in sorted_alt_bases if item[0] == alternate_base]
    if not len(sorted_alt_bases):
        return ([], None)
    if not len(alt_count) or sorted_alt_bases[0][1] - alt_count[0] >= max_depth_gap:
        alternate_base = sorted_alt_bases[0][0]
    sorted_alt_bases = [item[0] for item in sorted_alt_bases]
    return (sorted_alt_bases, alternate_base)


def output_from(base, gt21, genotype, alt_info_dict):
    """Resolve the highest-scoring genotype supported by the pileup."""
    ref = genotype[Genotype.homo_reference]
    hom = genotype[Genotype.homo_variant]
    het = genotype[Genotype.hetero_variant]
    ref_pair = GT21_LABELS_MAP[base + base]
    if ref >= 0.5 and gt21[ref_pair] >= 0.5:
        return None
    homo_Ref_probability = ref * gt21[ref_pair]
    homo_SNP_probabilities = [hom * gt21[i] for i in HOMO_SNP_GT21]
    hetero_SNP_probabilities = [het * gt21[i] for i in HETERO_SNP_GT21]
    homo_Ins_probabilities = [hom * gt21[GT21_Type.InsIns]]
    homo_Del_probabilities = [hom * gt21[GT21_Type.DelDel]]
    hetero_InsIns_probabilities = [het * gt21[GT21_Type.InsIns]]
    hetero_DelDel_probabilities = [het * gt21[GT21_Type.DelDel]]
    hetero_InsDel_probabilities = [het * gt21[GT21_Type.InsDel]]
    hetero_ACGT_Ins_probabilities = [het * gt21[GT21_Type.AIns + i] for i in range(4)]
    hetero_ACGT_Del_probabilities = [het * gt21[GT21_Type.ADel + i] for i in range(4)]

    reference_base = alternate_base = None
    while reference_base is None or alternate_base is None:
        maximum_probability = max(
            homo_Ref_probability,
            max(homo_SNP_probabilities),
            max(hetero_SNP_probabilities),
            max(homo_Ins_probabilities),
            max(homo_Del_probabilities),
            max(hetero_ACGT_Ins_probabilities),
            max(hetero_InsIns_probabilities),
            max(hetero_ACGT_Del_probabilities),
            max(hetero_DelDel_probabilities),
            max(hetero_InsDel_probabilities),
        )
        if maximum_probability == homo_Ref_probability:
            return None
        is_homo_SNP = maximum_probability in homo_SNP_probabilities
        is_hetero_SNP = maximum_probability in hetero_SNP_probabilities
        is_homo_insertion = maximum_probability in homo_Ins_probabilities
        is_hetero_ACGT_Ins = maximum_probability in hetero_ACGT_Ins_probabilities
        is_hetero_InsIns = maximum_probability in hetero_InsIns_probabilities
        is_homo_deletion = maximum_probability in homo_Del_probabilities
        is_hetero_ACGT_Del = maximum_probability in hetero_ACGT_Del_probabilities
        is_hetero_DelDel = maximum_probability in hetero_DelDel_probabilities
        is_insertion_and_deletion = maximum_probability in hetero_InsDel_probabilities
        if is_homo_SNP:
            reference_base = base
            idx = homo_SNP_probabilities.index(maximum_probability)
            (base1, base2) = homo_SNP_bases_from(homo_SNP_probabilities)
            alternate_base = base1 if base1 != reference_base else base2
            (sorted_alt_bases, alternate_base) = find_alt_base(alt_info_dict, alternate_base)
            if alternate_base is None or alternate_base == reference_base:
                homo_SNP_probabilities[idx] = 0
                continue
        elif is_hetero_SNP:
            (base1, base2) = hetero_SNP_bases_from(hetero_SNP_probabilities)
            idx = hetero_SNP_probabilities.index(maximum_probability)
            reference_base = base
            is_multi = base1 != reference_base and base2 != reference_base
            if is_multi:
                (sorted_alt_bases, _) = find_alt_base(alt_info_dict)
                if len(sorted_alt_bases) < 2:
                    hetero_SNP_probabilities[idx] = 0
                    continue
                alternate_base = ",".join(sorted_alt_bases[:2])
            else:
                alternate_base = base1 if base1 != reference_base else base2
                (sorted_alt_bases, alternate_base) = find_alt_base(alt_info_dict, alternate_base)
                if alternate_base is None or alternate_base == reference_base:
                    hetero_SNP_probabilities[idx] = 0
                    continue
        elif is_homo_insertion:
            idx = homo_Ins_probabilities.index(maximum_probability)
            insertion_bases = indel_bases(alt_info_dict, "I")
            insertion_length = len(insertion_bases)
            if insertion_length == 0:
                homo_Ins_probabilities[idx] = 0
                continue
            reference_base = base
            alternate_base = insertion_bases
        elif is_hetero_ACGT_Ins:
            idx = hetero_ACGT_Ins_probabilities.index(maximum_probability)
            hetero_Ins_base = ACGT[idx]
            insertion_bases = indel_bases(alt_info_dict, "I")
            insertion_length = len(insertion_bases)
            if insertion_length == 0:
                hetero_ACGT_Ins_probabilities[idx] = 0
                continue
            reference_base = base
            alternate_base = insertion_bases
            is_SNP_Ins_multi = hetero_Ins_base != reference_base
            if is_SNP_Ins_multi:
                (sorted_alt_bases, _) = find_alt_base(alt_info_dict)
                if len(sorted_alt_bases) == 0:
                    hetero_ACGT_Ins_probabilities[idx] = 0
                    continue
                else:
                    alternate_base = "{},{}".format(sorted_alt_bases[0], alternate_base)
        elif is_hetero_InsIns:
            idx = hetero_InsIns_probabilities.index(maximum_probability)
            insertion_bases_list = indel_bases(alt_info_dict, "I", multiple=True)
            if len(insertion_bases_list) < 2:
                hetero_InsIns_probabilities[idx] = 0
                continue
            (insertion_bases, another_insertion_bases) = insertion_bases_list
            reference_base = base
            alternate_base = insertion_bases
            alternate_base_1 = another_insertion_bases
            alternate_base_2 = alternate_base
            if alternate_base_1 != alternate_base_2:
                alternate_base = "{},{}".format(alternate_base_1, alternate_base_2)
            else:
                hetero_InsIns_probabilities[idx] = 0
                continue
        elif is_homo_deletion:
            idx = homo_Del_probabilities.index(maximum_probability)
            deletion_bases = indel_bases(alt_info_dict, "D")
            deletion_length = len(deletion_bases)
            if deletion_length == 0:
                homo_Del_probabilities[idx] = 0
                continue
            reference_base = base + deletion_bases
            alternate_base = reference_base[0]
        elif is_hetero_ACGT_Del:
            idx = hetero_ACGT_Del_probabilities.index(maximum_probability)
            hetero_Del_base = ACGT[idx]
            deletion_bases = indel_bases(alt_info_dict, "D")
            deletion_length = len(deletion_bases)
            if deletion_length == 0:
                hetero_ACGT_Del_probabilities[idx] = 0
                continue
            reference_base = base + deletion_bases
            alternate_base = reference_base[0]
            is_SNP_Del_multi = hetero_Del_base != reference_base[0]
            if is_SNP_Del_multi:
                alternate_base_1 = alternate_base
                alternate_base_2 = hetero_Del_base + reference_base[1:]
                alternate_base = "{},{}".format(alternate_base_1, alternate_base_2)
        elif is_hetero_DelDel:
            idx = hetero_DelDel_probabilities.index(maximum_probability)
            deletion_bases_list = indel_bases(alt_info_dict, "D", multiple=True)
            if len(deletion_bases_list) < 2:
                hetero_DelDel_probabilities[idx] = 0
                continue
            (deletion_bases, deletion_bases1) = deletion_bases_list
            reference_base = base + deletion_bases
            alternate_base = reference_base[0]
            alternate_base_1 = alternate_base
            alternate_base_2 = reference_base[0] + reference_base[len(deletion_bases1) + 1 :]
            if (
                alternate_base_1 != alternate_base_2
                and reference_base != alternate_base_1
                and (reference_base != alternate_base_2)
            ):
                alternate_base = "{},{}".format(alternate_base_1, alternate_base_2)
            else:
                hetero_DelDel_probabilities[idx] = 0
                continue
        elif is_insertion_and_deletion:
            idx = hetero_InsDel_probabilities.index(maximum_probability)
            insertion_bases = indel_bases(alt_info_dict, "I")
            insertion_length = len(insertion_bases)
            deletion_bases = indel_bases(alt_info_dict, "D")
            deletion_length = len(deletion_bases)
            if insertion_length == 0 or deletion_length == 0:
                hetero_InsDel_probabilities[idx] = 0
                continue
            reference_base = base + deletion_bases
            alternate_base = "{},{}".format(reference_base[0], insertion_bases + reference_base[1:])
    return (
        (
            is_homo_SNP,
            is_hetero_SNP,
            is_homo_insertion,
            is_hetero_ACGT_Ins,
            is_hetero_InsIns,
            is_homo_deletion,
            is_hetero_ACGT_Del,
            is_hetero_DelDel,
            is_insertion_and_deletion,
        ),
        (reference_base, alternate_base),
        maximum_probability,
    )


def output_with(chr_pos_seq, alt_info, gt21_probabilities, genotype_probabilities, emit):
    chromosome, position, sequence = chr_pos_seq.rsplit(":", 2)
    depth, evidence = alt_info.split("-", 1)
    read_depth = int(depth)
    fields = evidence.split()
    alt_info_dict = dict(zip(fields[::2], map(int, fields[1::2])))
    output_info = output_from(
        sequence[32], gt21_probabilities, genotype_probabilities, alt_info_dict
    )
    if output_info is None:
        return
    (
        (
            is_homo_SNP,
            is_hetero_SNP,
            is_homo_insertion,
            is_hetero_ACGT_Ins,
            is_hetero_InsIns,
            is_homo_deletion,
            is_hetero_ACGT_Del,
            is_hetero_DelDel,
            is_insertion_and_deletion,
        ),
        (reference_base, alternate_base),
        maximum_probability,
    ) = output_info
    if reference_base == alternate_base:
        return
    is_multi = "," in alternate_base
    if is_multi:
        genotype_string = GENOTYPES[Genotype.hetero_variant_multi]
    elif is_homo_SNP or is_homo_insertion or is_homo_deletion:
        genotype_string = GENOTYPES[Genotype.homo_variant]
    else:
        genotype_string = GENOTYPES[Genotype.hetero_variant]

    def decode_alt_info(alt_info_dict):
        alt_type_list = [{}, {}, {}]
        ref_count = 0
        for alt_type, count in alt_info_dict.items():
            if alt_type[0] == "X":
                alt_type_list[0][alt_type[1]] = count
            elif alt_type[0] == "I":
                alt_type_list[1][alt_type[1:]] = count
            elif alt_type[0] == "D":
                alt_type_list[2][alt_type[1:]] = count
            elif alt_type[0] == "R":
                ref_count = count
        ref_count = max(0, ref_count)
        return (alt_type_list, ref_count)

    (alt_type_list, ref_count) = decode_alt_info(alt_info_dict)
    supported_reads_count = 0
    alt_list_count = []
    if is_homo_SNP or is_hetero_SNP:
        alt_list_count = [alt_type_list[0].get(base, 0) for base in alternate_base.split(",")]
        supported_reads_count = sum(alt_list_count)
    elif is_homo_insertion or is_hetero_InsIns:
        base_list = alternate_base.split(",")
        for ins_bases in base_list:
            insertion_type_reads_count = (
                alt_type_list[1][ins_bases] if ins_bases in alt_type_list[1] else 0
            )
            supported_reads_count += insertion_type_reads_count
            alt_list_count.append(insertion_type_reads_count)
    elif is_hetero_ACGT_Ins:
        is_SNP_Ins_multi = is_multi
        SNP_base = alternate_base.split(",")[0][0] if is_SNP_Ins_multi else None
        ins_bases = alternate_base.split(",")[1] if is_SNP_Ins_multi else alternate_base
        supported_reads_for_SNP = (
            (alt_type_list[0][SNP_base] if SNP_base in alt_type_list[0] else 0)
            if is_SNP_Ins_multi
            else 0
        )
        supported_reads_for_ins = (
            alt_type_list[1][ins_bases] if ins_bases in alt_type_list[1] else 0
        )
        supported_reads_count = supported_reads_for_ins + supported_reads_for_SNP
        if SNP_base:
            alt_list_count.append(supported_reads_for_SNP)
        alt_list_count.append(supported_reads_for_ins)
    elif is_homo_deletion or is_hetero_DelDel:
        if len(alt_type_list[2]) > 0:
            if is_homo_deletion:
                del_bases = reference_base[1:] if len(reference_base) > 1 else None
                supported_reads_count = (
                    alt_type_list[2][del_bases] if del_bases in alt_type_list[2] else 0
                )
                alt_list_count.append(supported_reads_count)
            elif is_hetero_DelDel and len(alt_type_list[2]) > 1:
                for _bases in alternate_base.split(","):
                    _alt_len = len(reference_base) - len(_bases)
                    _tmp_cnt = [
                        alt_type_list[2][_i] for _i in alt_type_list[2] if len(_i) == _alt_len
                    ]
                    _read_count = _tmp_cnt[0] if len(_tmp_cnt) > 0 else 0
                    alt_list_count.append(_read_count)
                    supported_reads_count += _read_count
    elif is_hetero_ACGT_Del:
        # output_from emits the deletion first, followed by the padded SNP if present.
        alt_list_count = [alt_type_list[2].get(reference_base[1:], 0)]
        if is_multi:
            snp_base = alternate_base.split(",")[1][0]
            alt_list_count.append(alt_type_list[0].get(snp_base, 0))
        supported_reads_count = sum(alt_list_count)
    elif is_insertion_and_deletion:
        for _bases in alternate_base.split(","):
            _alt_len = len(reference_base) - len(_bases)
            if _alt_len < 0:
                ins_bases = (
                    _bases[: -(len(reference_base) - 1)] if len(reference_base) > 1 else _bases
                )
                _read_count = alt_type_list[1][ins_bases] if ins_bases in alt_type_list[1] else 0
            else:
                _tmp_cnt = [alt_type_list[2][_i] for _i in alt_type_list[2] if len(_i) == _alt_len]
                _read_count = _tmp_cnt[0] if len(_tmp_cnt) > 0 else 0
            alt_list_count.append(_read_count)
            supported_reads_count += _read_count
    allele_frequency = (supported_reads_count + 0.0) / read_depth if read_depth != 0 else 0.0
    if allele_frequency > 1:
        allele_frequency = 1
    quality_score = quality_score_from(maximum_probability)
    filtration_value = "PASS" if quality_score >= 2 else "LowQual"
    reference_base = convert_iupac_to_n(reference_base)
    alternate_base = convert_iupac_to_n(alternate_base)
    ad_alt = "," + ",".join([str(item) for item in alt_list_count])
    allele_depth = str(ref_count) + (ad_alt if len(alt_list_count) else "")
    allele_frequency_s = (
        "%.4f" % allele_frequency
        if len(alt_list_count) <= 1
        else ",".join(["%.4f" % min(1.0, 1.0 * item / read_depth) for item in alt_list_count])
    )
    emit(
        "%s\t%d\t.\t%s\t%s\t%.2f\t%s\t%s\tGT:GQ:DP:AD:AF\t%s:%d:%d:%s:%s"
        % (
            chromosome,
            int(position),
            reference_base,
            alternate_base,
            quality_score,
            filtration_value,
            ".",
            genotype_string,
            quality_score,
            read_depth,
            allele_depth,
            allele_frequency_s,
        )
    )
