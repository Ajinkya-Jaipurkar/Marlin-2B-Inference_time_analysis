# Citation verification log

Checked 2026-12-04. **Title and full author list** were checked against each
arXiv abstract page (arxiv.org/abs/<id>), or against the publisher page for
non-arXiv works. DBLP and Semantic Scholar were blocked from the drafting
environment, so **venue fields still need a DBLP pass** before submission. Where
a venue was confirmed from a primary page, it is marked below. The others come
from well-known publication records and are flagged "DBLP check".

The content claims in Related Work rest on **abstracts only**. Read each PDF
before submission and correct any claim that the full paper does not support.

| Key | arXiv / source | Title and authors checked | Venue checked against |
|---|---|---|---|
| krishna2017dense | 1705.00754 | yes | DBLP check (ICCV 2017) |
| zhou2018youcook2 | 1703.09788 | yes | DBLP check (AAAI 2018) |
| huang2020vitt | 2011.11760 | yes | DBLP check (AACL-IJCNLP 2020) |
| fujita2020soda | ECVA page, ECCV 2020 | yes | ECVA (primary) |
| vedantam2015cider | 1411.5726 | yes | DBLP check (CVPR 2015) |
| banerjee2005meteor | ACL Anthology W05-0909 | yes, from the Anthology's own BibTeX | ACL Anthology (primary) |
| zhou2018masked | 1804.00819 | yes | DBLP check (CVPR 2018) |
| wang2021pdvc | 2108.07781 | yes | DBLP check (ICCV 2021) |
| yang2023vid2seq | 2302.14115 | yes | arXiv comment "CVPR 2023 Camera-Ready" |
| zhou2024streaming | 2404.01297 | yes | CVF open access (CVPR 2024) |
| jo2023zerota | 2307.02682 | yes | arXiv only |
| lee2025vidchain | 2501.06761 | yes | AAAI copyright line in the PDF |
| cheng2026taprompting | 2601.02908 | yes | CVF open access (WACV 2026) |
| zeng2026padcaptioner | 2607.02963 | yes | arXiv only (the project notes say ECCV 2026, which is unconfirmed) |
| wu2025videonarrator | 2507.17050 | yes | CVF open access (ICCV 2025 Workshops, CVAM) |
| feng2026freedvc | DOI 10.1007/s11633-025-1585-x | yes, journal page | journal page (primary) |
| ge2026densestep2m | 2604.26565 | yes | arXiv only |
| bai2025qwen25vl | 2502.13923 | first 5 of 27 authors, then "others" | arXiv only |
| bai2025qwen3vl | 2511.21631 | first 5 of 64 authors, then "others" | arXiv only |
| marlin2b | HF model card | name, organization, license, and that no paper exists | model card; **pin the revision hash** |
| ren2024timechat | 2312.02051 | yes | DBLP check (CVPR 2024) |
| huang2024vtimellm | 2311.18445 | yes | DBLP check (CVPR 2024) |
| huang2024lita | 2403.19046 | yes | DBLP check (ECCV 2024) |
| guo2025trace | 2410.05643 | yes | arXiv comment "ICLR 2025" |
| liu2024etbench | 2409.18111 | yes | arXiv comment (NeurIPS 2024 D&B) |
| wang2024tarsier | 2407.00634 | yes | arXiv only |
| xu2024carebench | 2501.00513 | yes | arXiv only (a later venue may exist) |
| zhang2025timelens | 2512.14698 | yes | arXiv only |
| chai2024auroracap | 2410.03051 | yes | arXiv only (a later venue may exist) |
| song2024moviechat | 2307.16449 | yes | DBLP check (CVPR 2024) |
| gao2017tall | 1705.02101 | yes | DBLP check (ICCV 2017) |
| lei2021qvhighlights | 2107.09609 | yes | DBLP check (NeurIPS 2021) |
| lin2023univtg | 2307.16715 | yes | DBLP check (ICCV 2023) |
| zheng2024tfvtg | 2408.16219 | yes, from the author PDF | ECCV 2024 virtual site |
| wu2025numpro | 2411.10332 | yes | DBLP check (CVPR 2025) |
| wang2024timerefine | 2412.09601 | yes | arXiv only |
| pang2026measuretwice | 2503.09027 | yes | PDF header "Published as a conference paper at ICLR 2026" |
| holtzman2020curious | 1904.09751 | yes | DBLP check (ICLR 2020) |
| welleck2020unlikelihood | 1908.04319 | yes | DBLP check (ICLR 2020) |
| xu2022breakloop | 2206.02369 | yes | DBLP check (NeurIPS 2022) |
| keskar2019ctrl | 1909.05858 | yes | arXiv only |
| su2022contrastive | 2202.06417 | yes | DBLP check (NeurIPS 2022) |
| cao2026videostf | 2602.10639 | yes | arXiv only |
| madaan2023selfrefine | 2303.17651 | yes | DBLP check (NeurIPS 2023) |
| yu2023sevila | 2305.06988 | yes | DBLP check (NeurIPS 2023) |
| islam2024videorecap | 2402.13250 | yes | DBLP check (CVPR 2024) |
| shen2025zoomzero | 2512.14273 | yes | arXiv only |

**Deliberately not cited yet:**
* VideoChat (2305.06355): its arXiv page did not return metadata.
* ZoomV (2504.01407): its page was rate-limited.
* Qwen3.5: no technical report was found. Cite the Hugging Face model card once its revision is pinned.
* The three surveys in the project uploads: Liu & Song 2025, Qasim et al. 2023 (arXiv 2311.02538), and Abdar et al. 2023 (arXiv 2304.11431). Add one survey if Related Work needs a pointer, after checking its metadata.

**Added after the prior-work thread's cross-check (verified by me on arXiv):**
* wang2024mmduet (2411.17991): title and authors checked, and the repetition passages in Sec. 6.2 read in full. The other thread gives EMNLP 2025 Findings as the venue; DBLP check needed.
* baek2026rosdvc (2603.11439): the other thread gives CVPR 2026; DBLP check needed.
* jung2024vtune (2411.12951): the other thread gives CVPR 2025; DBLP check needed.
* liu2026videomind (2503.13444): arXiv comment "ICLR 2026 Camera Ready".
* Still pending: Sketch-Ground-Refine (CVPR 2021), E2DVC (CVPR 2025), TimeExpert, Grounded-VideoLLM, Sali4Vid.
| yang2023vidchapters | 2309.13952 | yes | DBLP check (NeurIPS 2023 D&B) |
