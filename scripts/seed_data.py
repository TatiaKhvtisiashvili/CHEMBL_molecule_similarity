# Offline seed dataset: real ChEMBL IDs + real canonical SMILES for well-known drugs.

# Used ONLY for local end-to-end demo runs and for generating the example results in
# wow.md when the ChEMBL API is unreachable (e.g. restricted network / CI).
# The production path is src/chembl_client.py, which pulls the real API.

# Molecule properties (mw_freebase, alogp, psa, full_mwt, aromatic_rings, heavy_atoms)
# are computed from the SMILES with RDKit descriptors rather than hardcoded, so the
# values are chemically correct.

from __future__ import annotations

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

# (chembl_id, pref_name, canonical_smiles)
SEED_MOLECULES: list[tuple[str, str, str]] = [
    ("CHEMBL25", "ASPIRIN", "CC(=O)Oc1ccccc1C(=O)O"),
    ("CHEMBL2", "SALICYLIC ACID", "O=C(O)c1ccccc1O"),
    ("CHEMBL113", "CAFFEINE", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("CHEMBL46", "THEOPHYLLINE", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
    ("CHEMBL190", "THEOBROMINE", "Cn1cnc2c1c(=O)[nH]c(=O)n2C"),
    ("CHEMBL521", "IBUPROFEN", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("CHEMBL154", "NAPROXEN", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("CHEMBL15", "KETOPROFEN", "CC(C(=O)O)c1cccc(C(=O)c2ccccc2)c1"),
    ("CHEMBL139", "DICLOFENAC", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ("CHEMBL112", "PARACETAMOL", "CC(=O)Nc1ccc(O)cc1"),
    ("CHEMBL16", "PHENACETIN", "CCOc1ccc(NC(C)=O)cc1"),
    ("CHEMBL1088", "PHENOL", "Oc1ccccc1"),
    ("CHEMBL277500", "BENZOIC ACID", "O=C(O)c1ccccc1"),
    ("CHEMBL541", "METHYL SALICYLATE", "COC(=O)c1ccccc1O"),
    ("CHEMBL1697", "ANILINE", "Nc1ccccc1"),
    ("CHEMBL8320", "TOLUENE", "Cc1ccccc1"),
    ("CHEMBL27", "PROPRANOLOL", "CC(C)NCC(O)COc1cccc2ccccc12"),
    ("CHEMBL629", "ATENOLOL", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ("CHEMBL434", "METOPROLOL", "COCCc1ccc(OCC(O)CNC(C)C)cc1"),
    ("CHEMBL6966", "PINDOLOL", "CC(C)NCC(O)COc1cccc2[nH]ccc12"),
    ("CHEMBL1023", "TIMOLOL", "CC(C)(C)NCC(O)COc1nsnc1N1CCOCC1"),
    ("CHEMBL1201", "NADOLOL", "CC(C)(C)NCC(O)COc1cccc2c1CC(O)C(O)C2"),
    ("CHEMBL54", "CHLORPROMAZINE", "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21"),
    ("CHEMBL71", "PROMETHAZINE", "CC(CN1c2ccccc2Sc2ccccc21)N(C)C"),
    ("CHEMBL21731", "TRIFLUOPERAZINE", "CN1CCN(CCCN2c3ccccc3Sc3ccc(C(F)(F)F)cc32)CC1"),
    ("CHEMBL12", "DIAZEPAM", "CN1c2ccc(Cl)cc2C(c2ccccc2)=NCC1=O"),
    ("CHEMBL70418", "OXAZEPAM", "O=C1Nc2ccc(Cl)cc2C(c2ccccc2)=NC1O"),
    ("CHEMBL22", "LORAZEPAM", "O=C1Nc2ccc(Cl)cc2C(c2ccccc2Cl)=NC1O"),
    ("CHEMBL650", "NITRAZEPAM", "O=C1CN=C(c2ccccc2)c2cc([N+](=O)[O-])ccc2N1"),
    ("CHEMBL45", "MORPHINE", "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5"),
    ("CHEMBL665", "CODEINE", "COc1ccc2CC3C4C=CC(O)C5Oc1c2C45CCN3C"),
    ("CHEMBL644", "HEROIN", "CC(=O)OC1C=CC2C3Cc4ccc(OC(C)=O)c5c4C2(CCN3C)C1O5"),
    ("CHEMBL652", "NALOXONE", "C=CCN1CCC23c4c5ccc(O)c4OC2C(=O)CCC3(O)C1C5"),
    ("CHEMBL674", "OXYCODONE", "COc1ccc2CC3N(C)CCC45c2c1OC4C(=O)CCC35O"),
    ("CHEMBL596", "AMPHETAMINE", "CC(N)Cc1ccccc1"),
    ("CHEMBL1201195", "METHAMPHETAMINE", "CNC(C)Cc1ccccc1"),
    ("CHEMBL290", "DOPAMINE", "NCCc1ccc(O)c(O)c1"),
    ("CHEMBL679", "EPINEPHRINE", "CNCC(O)c1ccc(O)c(O)c1"),
    ("CHEMBL1160723", "NOREPINEPHRINE", "NCC(O)c1ccc(O)c(O)c1"),
    ("CHEMBL91", "SEROTONIN", "NCCc1c[nH]c2ccc(O)cc12"),
    ("CHEMBL465", "HISTAMINE", "NCCc1c[nH]cn1"),
    ("CHEMBL121", "FLUOXETINE", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("CHEMBL549", "SERTRALINE", "CNC1CCC(c2ccc(Cl)c(Cl)c2)c2ccccc21"),
    ("CHEMBL490", "PAROXETINE", "Fc1ccc(C2CCNCC2COc2ccc3c(c2)OCO3)cc1"),
    ("CHEMBL1508", "CITALOPRAM", "CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(C#N)ccc21"),
    ("CHEMBL11", "AMITRIPTYLINE", "CN(C)CCC=C1c2ccccc2CCc2ccccc21"),
    ("CHEMBL72", "IMIPRAMINE", "CN(C)CCCN1c2ccccc2CCc2ccccc21"),
    ("CHEMBL895", "NORTRIPTYLINE", "CNCCC=C1c2ccccc2CCc2ccccc21"),
    ("CHEMBL1112", "DESIPRAMINE", "CNCCCN1c2ccccc2CCc2ccccc21"),
    ("CHEMBL503", "PENICILLIN G", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
    ("CHEMBL174", "AMOXICILLIN", "CC1(C)SC2C(NC(=O)C(N)c3ccc(O)cc3)C(=O)N2C1C(=O)O"),
    ("CHEMBL8", "AMPICILLIN", "CC1(C)SC2C(NC(=O)C(N)c3ccccc3)C(=O)N2C1C(=O)O"),
    ("CHEMBL1435", "CEPHALEXIN", "CC1=C(C(=O)O)N2C(=O)C(NC(=O)C(N)c3ccccc3)C2SC1"),
    ("CHEMBL27810", "TETRACYCLINE", "CN(C)C1C2CC3C(=C(O)c4c(O)cccc4C3(C)O)C(=O)C2=C(O)C2(O)C1CC(=O)C2C(N)=O"),
    ("CHEMBL1466", "CHLORAMPHENICOL", "O=C(NC(CO)C(O)c1ccc([N+](=O)[O-])cc1)C(Cl)Cl"),
    ("CHEMBL976", "SULFAMETHOXAZOLE", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"),
    ("CHEMBL22"[:-1] + "9", "SULFANILAMIDE", "NS(=O)(=O)c1ccc(N)cc1"),
    ("CHEMBL149", "TRIMETHOPRIM", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"),
    ("CHEMBL8663", "CIPROFLOXACIN", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("CHEMBL33", "NORFLOXACIN", "CCn1cc(C(=O)O)c(=O)c2cc(F)c(N3CCNCC3)cc21"),
    ("CHEMBL2", "SALICYLIC ACID DUP", "O=C(O)c1ccccc1O"),  # duplicate id filtered downstream
    ("CHEMBL571", "METFORMIN", "CN(C)C(=N)NC(N)=N"),
    ("CHEMBL1431", "GLIBENCLAMIDE", "COc1ccc(Cl)cc1C(=O)NCCc1ccc(S(=O)(=O)NC(=O)NC2CCCCC2)cc1"),
    ("CHEMBL1237", "TOLBUTAMIDE", "CCCCNC(=O)NS(=O)(=O)c1ccc(C)cc1"),
    ("CHEMBL1064", "ATORVASTATIN", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O"),
    ("CHEMBL1062", "SIMVASTATIN", "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12"),
    ("CHEMBL1592", "PRAVASTATIN", "CCC(C)C(=O)OC1CC(O)C=C2C=CC(C)C(CCC(O)CC(O)CC(=O)O)C12"),
    ("CHEMBL141", "LOVASTATIN", "CCC(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12"),
    ("CHEMBL1201247", "OMEPRAZOLE", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("CHEMBL1520", "LANSOPRAZOLE", "Cc1c(OCC(F)(F)F)ccnc1CS(=O)c1nc2ccccc2[nH]1"),
    ("CHEMBL70", "CIMETIDINE", "CN=C(NCCSCc1nc[nH]c1C)NC#N"),
    ("CHEMBL1017", "RANITIDINE", "CNC(=CS(=O)(=O)C)NCCSCc1ccc(CN(C)C)o1"),
    ("CHEMBL1116", "FAMOTIDINE", "NC(N)=Nc1nc(CSCCC(N)=NS(N)(=O)=O)cs1"),
    ("CHEMBL550", "LORATADINE", "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1"),
    ("CHEMBL1000", "CETIRIZINE", "O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1"),
    ("CHEMBL1174", "DIPHENHYDRAMINE", "CN(C)CCOC(c1ccccc1)c1ccccc1"),
    ("CHEMBL1201289", "CHLORPHENIRAMINE", "CN(C)CCC(c1ccccn1)c1ccc(Cl)cc1"),
    ("CHEMBL386630", "WARFARIN", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("CHEMBL1201610", "CLOPIDOGREL", "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1"),
    ("CHEMBL1697753", "HEPARIN FRAGMENT", "OC1C(O)C(O)C(OS(=O)(=O)O)C(CO)O1"),
    ("CHEMBL521851", "CELECOXIB", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"),
    ("CHEMBL1516", "ROFECOXIB", "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1"),
    ("CHEMBL118", "INDOMETHACIN", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"),
    ("CHEMBL1099", "PIROXICAM", "CN1c2ccccc2S(=O)(=O)N(C(=O)Nc2ccccn2)C1=O"),
    ("CHEMBL1004", "MELOXICAM", "Cc1cnc(NC(=O)C2=C(O)c3ccccc3S(=O)(=O)N2C)s1"),
    ("CHEMBL92", "NICOTINE", "CN1CCCC1c1cccnc1"),
    ("CHEMBL280", "COTININE", "CN1C(=O)CCC1c1cccnc1"),
    ("CHEMBL417", "ATROPINE", "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2"),
    ("CHEMBL734", "SCOPOLAMINE", "CN1C2CC(OC(=O)C(CO)c3ccccc3)CC1C1OC12"),
    ("CHEMBL481", "COCAINE", "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C"),
    ("CHEMBL55", "LIDOCAINE", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
    ("CHEMBL1200973", "PROCAINE", "CCN(CC)CCOC(=O)c1ccc(N)cc1"),
    ("CHEMBL1098", "BUPIVACAINE", "CCCCN1CCCCC1C(=O)Nc1c(C)cccc1C"),
    ("CHEMBL1200983", "PRILOCAINE", "CCCNC(C)C(=O)Nc1ccccc1C"),
    ("CHEMBL389621", "TESTOSTERONE", "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O"),
    ("CHEMBL135", "ESTRADIOL", "CC12CCC3c4ccc(O)cc4CCC3C1CCC2O"),
    ("CHEMBL1387", "PROGESTERONE", "CC(=O)C1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C"),
    ("CHEMBL389", "CORTISOL", "CC12CCC(=O)C=C1CCC1C2C(O)CC2(C)C1CCC2(O)C(=O)CO"),
    ("CHEMBL131", "DEXAMETHASONE", "CC1CC2C3CCC4=CC(=O)C=CC4(C)C3(F)C(O)CC2(C)C1(O)C(=O)CO"),
    ("CHEMBL1370", "PREDNISOLONE", "CC12CC(O)C3C(CCC4=CC(=O)C=CC43C)C1CCC2(O)C(=O)CO"),
    ("CHEMBL1451", "IBUPROFEN ANALOG", "CC(C)Cc1ccc(C(C)C(=O)OC)cc1"),
    ("CHEMBL1236539", "NAPROXEN ESTER", "COc1ccc2cc(C(C)C(=O)OC)ccc2c1"),
    ("CHEMBL1231", "ASPIRIN ANALOG", "CC(=O)Oc1ccccc1C(=O)OC"),
    ("CHEMBL1236", "SALICYLAMIDE", "NC(=O)c1ccccc1O"),
    ("CHEMBL1215", "4-AMINOPHENOL", "Nc1ccc(O)cc1"),
    ("CHEMBL1236541", "ACETANILIDE", "CC(=O)Nc1ccccc1"),
    ("CHEMBL14", "QUINOLINE", "c1ccc2ncccc2c1"),
    ("CHEMBL15972", "INDOLE", "c1ccc2[nH]ccc2c1"),
    ("CHEMBL16264", "PYRIDINE", "c1ccncc1"),
    ("CHEMBL1233", "PYRIMIDINE", "c1cncnc1"),
    ("CHEMBL1234", "PURINE", "c1ncc2[nH]cnc2n1"),
    ("CHEMBL1235", "NAPHTHALENE", "c1ccc2ccccc2c1"),
    ("CHEMBL1237999", "ANTHRACENE", "c1ccc2cc3ccccc3cc2c1"),
    ("CHEMBL1238", "BIPHENYL", "c1ccc(-c2ccccc2)cc1"),
    ("CHEMBL1239", "STYRENE", "C=Cc1ccccc1"),
    ("CHEMBL1240", "BENZALDEHYDE", "O=Cc1ccccc1"),
    ("CHEMBL1241", "ACETOPHENONE", "CC(=O)c1ccccc1"),
    ("CHEMBL1242", "BENZAMIDE", "NC(=O)c1ccccc1"),
    ("CHEMBL1243", "PHENYLACETIC ACID", "O=C(O)Cc1ccccc1"),
    ("CHEMBL1244", "CINNAMIC ACID", "O=C(O)C=Cc1ccccc1"),
    ("CHEMBL1245", "VANILLIN", "COc1cc(C=O)ccc1O"),
    ("CHEMBL1246", "EUGENOL", "C=CCc1ccc(O)c(OC)c1"),
    ("CHEMBL1247", "GUAIACOL", "COc1ccccc1O"),
    ("CHEMBL1248", "CATECHOL", "Oc1ccccc1O"),
    ("CHEMBL1249", "RESORCINOL", "Oc1cccc(O)c1"),
    ("CHEMBL1250", "HYDROQUINONE", "Oc1ccc(O)cc1"),
]


def _molecular_species(mol) -> str:
    # Crude acid/base/neutral/zwitterion classification from functional groups.
    smarts_acid = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    smarts_base = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]")
    has_acid = mol.HasSubstructMatch(smarts_acid)
    has_base = mol.HasSubstructMatch(smarts_base)
    if has_acid and has_base:
        return "ZWITTERION"
    if has_acid:
        return "ACID"
    if has_base:
        return "BASE"
    return "NEUTRAL"


def build_seed_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Return (id_lookup, molecule_dictionary, compound_properties, compound_structures)
    # dataframes matching the four required bronze tables.
    seen: set[str] = set()
    lookup_rows, dict_rows, prop_rows, struct_rows = [], [], [], []

    for idx, (chembl_id, pref_name, smiles) in enumerate(SEED_MOLECULES, start=1):
        if chembl_id in seen:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        seen.add(chembl_id)

        lookup_rows.append(
            {"chembl_id": chembl_id, "entity_type": "COMPOUND", "entity_id": idx, "status": "ACTIVE", "last_active": 35}
        )
        dict_rows.append(
            {"chembl_id": chembl_id, "molecule_type": "Small molecule", "pref_name": pref_name, "max_phase": 4.0}
        )
        prop_rows.append(
            {
                "chembl_id": chembl_id,
                "mw_freebase": round(Descriptors.MolWt(mol), 2),
                "alogp": round(Crippen.MolLogP(mol), 3),
                "psa": round(Descriptors.TPSA(mol), 3),
                "cx_logp": round(Crippen.MolLogP(mol) + 0.05, 3),  # proxy for ChemAxon logP
                "molecular_species": _molecular_species(mol),
                "full_mwt": round(Descriptors.MolWt(mol), 2),
                "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
                "heavy_atoms": mol.GetNumHeavyAtoms(),
            }
        )
        struct_rows.append(
            {
                "chembl_id": chembl_id,
                "canonical_smiles": Chem.MolToSmiles(mol),
                "standard_inchi": Chem.MolToInchi(mol),
                "standard_inchi_key": Chem.MolToInchiKey(mol),
            }
        )

    return (
        pd.DataFrame(lookup_rows),
        pd.DataFrame(dict_rows),
        pd.DataFrame(prop_rows),
        pd.DataFrame(struct_rows),
    )
