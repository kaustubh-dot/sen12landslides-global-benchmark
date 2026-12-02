IEEE project report

Landslide Detection and Prediction Using Multimodal Fusion
U-TAE Experiments on Sen12Landslides

Author: Kaustubh Rajesh Upadhya
Student Roll: S20240030379
Mentor: Dr Sumanta Chandra Mishra Sharma

report.tex uses the IEEEtran conference class on A4 paper. The bibliography
is embedded and requires no separate BibTeX pass. The figures/ and tables/
directories are sufficient for standalone compilation:

    cd paper
    tectonic report.tex

Alternatively use latexmk -pdf report.tex or upload report.tex, figures/, and
tables/ to Overleaf and select pdfLaTeX.

From the repository root, python paper/build_assets.py rebuilds the tables
and scientific figures from the public results/ files. That step needs NumPy,
pandas, Matplotlib, and Pillow. Python and the dataset are not required merely
to compile the included LaTeX source.

The project repository is:
https://github.com/kaustubh-dot/sen12landslides-global-benchmark
