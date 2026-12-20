"""Checks for the reference-list filter and the title-prefixed embedding input.

Run with ``python tests/test_chunk_filters.py``; touches no index and no model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import chunking  # noqa: E402
from rag.chunking import embedding_text, is_reference_list  # noqa: E402
from rag.config import TITLE_PREFIX_MAX_CHARS  # noqa: E402

AUTHOR_YEAR_REFS = (
    "Navarro, J. F., Frenk, C. S., & White, S. D. M. 1997, ApJ, 490, 493 "
    "Nagai, D., Kravtsov, A. V., & Vikhlinin, A. 2007, ApJ, 668, 1 "
    "Bell E. F., et al., 2004, ApJ, 608, 752 Benson A. J., 2012, New Astron., 17, 175 "
    "Springel, V., White, S. D. M., & Hernquist, L. 2005, MNRAS, 364, 1105 "
    "Tinker, J. L., Kravtsov, A. V., Klypin, A., et al. 2008, ApJ, 688, 709 "
    "Sheth, R. K., & Tormen, G. 1999, MNRAS, 308, 119 "
    "Zheng, Z., Coil, A. L., & Zehavi, I. 2007, ApJ, 667, 760 "
)
NUMBERED_REFS = (
    "[21] L. Senatore, Bias in the Effective Field Theory of Large Scale Structures, "
    "JCAP 1511 (2015) 007 [1406.7843]. [22] M. Mirbabayi, F. Schmidt and M. Zaldarriaga, "
    "Biased Tracers and Time Evolution, JCAP 1507 (2015) 030 [1412.5169]. "
    "[23] R. Angulo, M. Fasiello, L. Senatore and Z. Vlah, On the Statistics of Biased "
    "Tracers in the Effective Field Theory of Large Scale Structures, JCAP 1509 (2015) 029 "
    "[1503.08826]. [24] V. Desjacques, D. Jeong and F. Schmidt, Large-Scale Galaxy Bias, "
    "Phys. Rept. 733 (2018) 1 [1611.09787]. [25] P. McDonald and A. Roy, Clustering of dark "
    "matter tracers: generalizing bias for the coming era of precision LSS, JCAP 0908 (2009) "
    "020 [0902.0991]. [26] T. Baldauf, U. Seljak, V. Desjacques and P. McDonald, Evidence "
    "for Quadratic Tidal Tensor Bias from the Halo Bispectrum, Phys. Rev. D86 (2012) 083540."
)
BODY = (
    "We measure the kinematic Sunyaev-Zel'dovich signal by stacking the temperature map at "
    "the positions of the galaxies, weighting each by its reconstructed velocity. The "
    "resulting profile is consistent with the one found by Schaan et al. (2021) and "
    "Hadzhiyska et al. (2024), and it is detected at high significance in all of the "
    "redshift bins that we consider in this work. In the outskirts the gas is more extended "
    "than the dark matter, which is the behaviour expected from feedback in the simulations "
    "of Springel et al. (2018) and of Schaye et al. (2023) that we compare with in Section 5."
)


def main() -> None:
    """Run the checks; raises ``AssertionError`` on the first failure."""
    assert is_reference_list(AUTHOR_YEAR_REFS)
    assert is_reference_list(NUMBERED_REFS)
    assert not is_reference_list(BODY)  # citations in running text are not a reference list
    # A chunk straddling the end of the paper and the start of its references is kept.
    assert not is_reference_list(BODY + " REFERENCES " + AUTHOR_YEAR_REFS)
    assert not is_reference_list(NUMBERED_REFS + " Appendix A. " + BODY)
    assert not is_reference_list("")

    assert embedding_text("A Title", "chunk") == "A Title\n\nchunk"
    assert embedding_text("", "chunk") == "chunk"
    long_title = "T" * (TITLE_PREFIX_MAX_CHARS + 50)
    assert embedding_text(long_title, "chunk") == "T" * TITLE_PREFIX_MAX_CHARS + "\n\nchunk"
    enabled = chunking.EMBED_TITLE_PREFIX
    chunking.EMBED_TITLE_PREFIX = False
    try:
        assert embedding_text("A Title", "chunk") == "chunk"
    finally:
        chunking.EMBED_TITLE_PREFIX = enabled
    print("All chunk-filter checks passed.")


if __name__ == "__main__":
    main()
