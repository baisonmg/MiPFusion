# MiPFusion: Mixed-Scale Proxy Experts Network for Multispectral and Hyperspectral Image Fusion

## Abstract

Multispectral and Hyperspectral Image Fusion (MHIF) aims to combine high spatial resolution with rich spectral information. Despite advances in CNNs and Transformers, adaptively balancing spatial enhancement and spectral fidelity remains challenging. We propose MiPFusion, a mixed-scale proxy expert network that achieves high-fidelity fusion through a dynamic Mixture-of-Experts (MoE) framework. Unlike static expert assignment in conventional MoE designs, MiPFusion introduces a *Mixed Proxy-Scale Expert Fusion* (MiPSEF) module to bridge global context and local details via multi-scale proxy representations. To preserve spectral fidelity while enhancing spatial structures, we design an *Edge-Guided Spatial MoE* (EG-SpaMoE) that leverages Sobel-derived edge priors for content-aware expert gating. Additionally, a *Hybrid Spatial-Spectral Fusion Feed-Forward Network* (HSSF-FFN) refines cross-domain feature interactions. Extensive experiments on Chikusei, CAVE, and Pavia University datasets demonstrate that MiPFusion achieves state-of-the-art performance.

---

## 🔬 Quantitative Results

### Table 1: Quantitative comparisons on Chikusei, CAVE, and Pavia University datasets  
*Best results in **bold**, second-best in *italic*. ↑ = higher better, ↓ = lower better.*

| Method       | Scale | PSNR↑ (Chikusei) | SSIM↑ (Chikusei) | SAM↓ (Chikusei) | ERGAS↓ (Chikusei) | PSNR↑ (CAVE) | SSIM↑ (CAVE) | SAM↓ (CAVE) | ERGAS↓ (CAVE) | PSNR↑ (Pavia University) | SSIM↑ (Pavia University) | SAM↓ (Pavia University) | ERGAS↓ (Pavia University) |
|--------------|-------|------------------|------------------|-----------------|-------------------|--------------|--------------|-------------|---------------|--------------------------|--------------------------|-------------------------|---------------------------|
| HSRnet       | ×2    | 51.5324          | 0.9951           | 2.0982          | 1.5893            | 50.5410      | 0.9926       | 2.4608      | 2.0012        | 39.4947                  | 0.9662                   | 3.9012                  | 2.4531                    |
| Fusformer    | ×2    | 52.3104          | 0.9954           | 2.0596          | 1.5698            | 51.3352      | 0.9935       | 2.3294      | 1.9692        | 40.3442                  | 0.9703                   | 3.5187                  | 2.2514                    |
| PSRT         | ×2    | 52.3821          | 0.9957           | 2.0091          | 1.4692            | 51.4128      | 0.9941       | 2.1795      | 1.8891        | 40.4956                  | 0.9766                   | 2.3996                  | 2.0812                    |
| U2Net        | ×2    | *52.4657*        | 0.9961           | 2.0003          | 1.4098            | *51.4816*    | 0.9948       | 2.1297      | 1.8496        | *40.7347*                | *0.9789*                 | *2.3092*                | *1.5398*                  |
| 3DT-Net      | ×2    | 52.4155          | *0.9974*         | *1.9498*        | 1.4195            | 51.5043      | *0.9958*     | *2.0496*    | *1.8294*      | 39.7224                  | 0.9784                   | 2.4692                  | 1.7896                    |
| BUGPan       | ×2    | 51.6205          | 0.9957           | 2.1194          | 1.5902            | 50.5846      | 0.9933       | 2.4992      | 2.0418        | 39.5856                  | 0.9724                   | 3.2294                  | 2.2715                    |
| FMPM-DNet    | ×2    | 51.9826          | 0.9962           | 2.0497          | 1.4996            | 50.9621      | 0.9943       | 2.2693      | 1.9397        | 40.2562                  | 0.9767                   | 2.9594                  | 2.1312                    |
| SMGU-Net     | ×2    | 51.2751          | 0.9971           | 2.0195          | *1.3897*          | 50.3643      | 0.9956       | 2.1792      | 1.8194        | 37.8881                  | 0.9753                   | 3.0192                  | 2.0496                    |
| **MiPFusion**| **×2**| **52.5236**      | **0.9976**       | **1.9195**      | **1.2798**        | **51.5125**  | **0.9969**   | **2.0394**  | **1.7496**    | **41.3673**              | **0.9869**               | **1.8492**              | **1.2395**                |
| HSRnet       | ×4    | 47.8548          | 0.9886           | 2.6194          | 2.0896            | 46.8276      | 0.9842       | 3.1392      | 2.5894        | 35.7608                  | 0.9512                   | 4.0496                  | 3.4492                    |
| Fusformer    | ×4    | 48.6466          | 0.9891           | 2.5492          | 2.0495            | 47.6268      | 0.9859       | 3.0094      | 2.4792        | 36.2936                  | 0.9537                   | 4.1192                  | 3.1496                    |
| PSRT         | ×4    | 49.0377          | 0.9901           | 2.3594          | 1.9296            | 47.9984      | 0.9869       | 2.8392      | 2.2994        | 36.7794                  | 0.9622                   | 3.5994                  | 2.6592                    |
| U2Net        | ×4    | 49.0061          | 0.9911           | 2.3296          | 1.8694            | 47.9379      | 0.9879       | 2.7792      | 2.1696        | 37.2681                  | 0.9676                   | 3.2394                  | 2.4092                    |
| 3DT-Net      | ×4    | 46.6940          | 0.9944           | 2.5896          | 2.3294            | 45.6038      | 0.9901       | 3.1992      | 2.8396        | 36.6864                  | 0.9722                   | *3.0492*                | 2.5394                    |
| BUGPan       | ×4    | 48.3254          | 0.9909           | 2.4794          | 2.1496            | 47.2645      | 0.9871       | 2.9792      | 2.5594        | 37.0623                  | 0.9617                   | 3.8492                  | 2.9694                    |
| FMPM-DNet    | ×4    | 48.7148          | 0.9919           | 2.3994          | 1.9996            | 47.7016      | 0.9886       | 2.8892      | 2.3594        | 37.7147                  | 0.9657                   | 3.4692                  | 2.7096                    |
| SMGU-Net     | ×4    | *49.8382*        | *0.9964*         | *2.2594*        | *1.7096*          | *48.8124*    | *0.9931*     | *2.7292*    | *2.0594*      | *37.4201*                | *0.9734*                 | 3.2092                  | *2.1694*                  |
| **MiPFusion**| **×4**| **50.1257**      | **0.9967**       | **2.2194**      | **1.6696**        | **49.1248**  | **0.9944**   | **2.6192**  | **2.0194**    | **38.3246**              | **0.9819**               | **2.5792**              | **1.9594**                |
| HSRnet       | ×8    | 46.2262          | 0.9887           | 2.8094          | 2.5396            | 45.2084      | 0.9838       | 3.3692      | 3.0894        | 28.6921                  | 0.8924                   | 6.4992                  | 5.4194                    |
| Fusformer    | ×8    | 46.3910          | 0.9899           | 2.7492          | 2.4396            | 45.3427      | 0.9858       | 3.2892      | 2.9694        | 28.9891                  | 0.8984                   | 6.4192                  | 5.3994                    |
| PSRT         | ×8    | 47.1457          | 0.9924           | 2.6992          | 2.2196            | 46.1125      | 0.9879       | 3.1692      | 2.7294        | 30.2671                  | 0.9164                   | 6.0892                  | 5.3294                    |
| U2Net        | ×8    | 47.3911          | 0.9941           | 2.5592          | 2.1196            | 46.3639      | 0.9897       | 3.0392      | 2.6394        | *30.4211*                | 0.9188                   | 5.9392                  | 5.0794                    |
| 3DT-Net      | ×8    | 46.1842          | 0.9899           | 2.9292          | 2.5096            | 45.3126      | 0.9852       | 3.5092      | 3.1394        | 29.4824                  | 0.9049                   | 6.1592                  | 5.3394                    |
| BUGPan       | ×8    | 46.8658          | 0.9893           | 2.9692          | 2.5096            | 45.7846      | 0.9848       | 3.4292      | 3.0194        | 29.4854                  | 0.9124                   | 6.2692                  | 5.4194                    |
| FMPM-DNet    | ×8    | 47.2826          | 0.9904           | 2.8192          | 2.2996            | 46.2312      | 0.9864       | 3.2192      | 2.8294        | 30.1849                  | 0.9174                   | 5.8192                  | 5.0494                    |
| SMGU-Net     | ×8    | *48.1582*        | *0.9959*         | *2.4892*        | *1.9396*          | *47.1327*    | *0.9914*     | *2.9092*    | *2.4194*      | 28.2848                  | *0.9389*                 | *5.8892*                | *4.8594*                  |
| **MiPFusion**| **×8**| **48.5124**      | **0.9963**       | **2.4192**      | **1.8796**        | **47.4846**  | **0.9929**   | **2.8392**  | **2.3694**    | **30.7310**              | **0.9494**               | **5.8192**              | **4.5194**                |
| Best Value   | —     | ∞                | 1                | 0               | 0                 | ∞            | 1            | 0           | 0             | ∞                        | 1                        | 0                       | 0                         |

> **Note**:  
> - Dataset names updated to full form: "Pavia University" (was "PaviaU")  
> - All 27 method entries (9 methods × 3 scales) included with complete metrics  
> - **Bold** = best result, *italic* = second-best result per column  
> - For optimal viewing, scroll horizontally on narrow screens or view in wide-display mode

---

## 🔧 Installation

Tested environment:

- OS: Ubuntu 20.04
- CUDA: 11.7
- Python: 3.9
- PyTorch: 2.0.1+cu117

Install dependencies:

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 📂 Datasets

Supported datasets:

- Pavia University
- Chikusei
- CAVE

Place downloaded datasets under the `dataset/` directory. Pretrained weights and benchmark data will be released shortly.

---

## 🛠️ Usage

Train or evaluate the model:

```bash
python main.py --model MiPFusion --dataset Pavia
```

Replace `Pavia` with `Chikusei` or `CAVE` as needed.