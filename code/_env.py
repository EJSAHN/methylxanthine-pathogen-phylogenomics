import os
import sys

# Ensure deterministic single-threaded BLAS and clean Windows conda DLL resolution
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

if sys.platform == "win32":
    lib_bin = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(lib_bin):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(lib_bin)
        os.environ["PATH"] = lib_bin + os.pathsep + os.environ.get("PATH", "")

# Portable project directory constants (supports clean-room replay from any directory)
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
DATA_RAW = os.path.join(BASE_DIR, "data_raw")
DATA_CURATED = os.path.join(BASE_DIR, "data_curated")
PROTOCOL_DIR = os.path.join(BASE_DIR, "protocol")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MANUSCRIPT_DIR = os.path.join(BASE_DIR, "manuscript")
TESTS_DIR = os.path.join(BASE_DIR, "tests")

# Single-source-of-truth output manifest shared by scripts 17, 18, 19, and 20
MANUSCRIPT_STEM = "Manuscript_Main"
COVER_LETTER_STEM = "Cover_Letter"
SUPP_XLSX_NAME = "Supplementary_Data_S1.xlsx"
FIGURE_STEMS = (
    "Figure_1_Repertoire_and_Phylogenetic_Scale",
    "Figure_2_CrossKingdom_Interaction_Trophic_and_Screen",
    "Figure_3_Ortholog_3D_Pockets_and_Codon_Selection",
    "Figure_4_CAMERA_InPlanta_Transcriptomics",
)
PILOT_DECISION_NO_SIGNAL = "NO_REPLICATED_SUBFAMILY_SIGNAL_IN_AVAILABLE_DATA"

for _d in (DATA_CURATED, RESULTS_DIR, FIGURES_DIR):
    os.makedirs(_d, exist_ok=True)
