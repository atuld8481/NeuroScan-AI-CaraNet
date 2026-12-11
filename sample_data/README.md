# Sample MRI Test Data

This folder contains sample MRI data for testing the NeuroScan AI brain tumor segmentation application.

## Available Files

| File | Description |
|---|---|
| `BraTS_00006_slice_090.npy` | Sample brain MRI with T1ce, T2 and FLAIR channels |
| `BraTS_00006_slice_090_mask.npy` | Corresponding ground-truth segmentation mask |

## How to Use

1. Download the MRI file from this folder.
2. Open the [NeuroScan AI Live Application](https://neuroscan-ai-caranet-xfwe2pwwu2ptthvjezlymk.streamlit.app/).
3. Upload `BraTS_00006_slice_090.npy` in the MRI Data section.
4. Run the segmentation.
5. Optionally upload the corresponding mask in the Ground Truth section to calculate the Dice Score.
6. View the segmentation results and download the PDF report.

**Note:** The MRI file contains three channels in the order T1ce, T2 and FLAIR. The sample is intended for research and educational testing only.
