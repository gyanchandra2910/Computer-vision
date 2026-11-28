# Lab 06 · Watershed segmentation

Both notebooks rectify a photographed A4 sheet, find foreground markers, apply marker-controlled watershed, and count the final regions using connected components.

- [Circle and dot counting](watershed-circle-counting.ipynb) detected 20 marks on the sample sheet.
- [Coin counting comparison](watershed-coin-counting.ipynb) compares overlapping and non-overlapping coins. It detected 12 in each scene. In the overlapping scene, watershed split four foreground clusters into 12 regions.

Open the notebooks in this directory to use the sample inputs in [images](images/). For Colab, upload the relevant input JPEGs to the notebook's working directory.

The [coin comparison summary](Assignment_6_Question_2_Outputs/comparison_summary.csv) reports the counts. The [overlapping-coin result](Assignment_6_Question_2_Outputs/overlapping_coins/06_connected_components_labeled.png) shows the labeled regions.
