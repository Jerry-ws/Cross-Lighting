# MVTec AD 2 — 跨光照工業影像異常偵測

[English](README.en.md)

只用原照明的正常品訓練，到了另一種照明後，瑕疵可能比反光還不顯眼。這個實驗在 Can、Sheet Metal、Vial 三類上檢查影像異常分數、瑕疵定位，以及固定警報門檻的誤報和漏檢。最明確的改善來自保留物件長寬比與提高有效解析度；Can 仍是失敗類別。

三類的保留長寬比 PatchCore-style 基準，image AUROC 從 0.654 提升至 0.797；這項比較同時增加了特徵庫容量，下文有拆開的消融。對工廠更直接的結果是 [Sheet Metal 警報研究](docs/sheet_metal.md)：融合模型 AUROC 0.958，固定門檻仍誤報 20% 的新照明正常影像。5-shot 校正把分組抽樣的平均誤報降至 10%，漏檢卻升至 15%；面對完全未見的照明條件，校正結果進一步退化。這些數字來自公開資料的不同協議，不代表產線表現。

## 方法

```mermaid
flowchart LR
    A[原照明 train/good] --> B[PatchCore-style 正常特徵庫]
    A --> C[固定 DINOv2 正常特徵庫]
    D[validation/good] --> E[正常分數校正與門檻]
    B --> F[異常分數與熱圖]
    C --> F
    E --> F
    F --> G[新照明 test_public 評估]
```

- **PatchCore-style：**以固定 WideResNet-50-2 抽特徵，從正常訓練圖建立有限大小的記憶庫，靠最近鄰距離找異常。此實作是單 backbone、有限 coreset 的基準，並非官方 ensemble。
- **輸入形狀：**原先把每張圖壓成 `512×512`；改善版固定高 512、保留原長寬比，Can、Sheet Metal、Vial 分別約為 `512×1120`、`512×2048`、`512×384`。長條 Sheet Metal 不再被壓扁。
- **DINOv2 與融合：**另一支固定 DINOv2 ViT-S/14 patch 特徵。兩支分數與熱圖只用 `validation/good` 做 robust 校正，固定 0.5/0.5 融合；不拿 public defect 調每類權重。
- **資料權限：**`train/good` 建特徵庫，`validation/good` 設正常門檻；`test_public` 的 defect label 與 mask 只在評分時讀。同一 object/scene ID 的不同光照成組，不能當作互不相關的 few-shot 樣本。

PatchCore-style 對每個測試 patch 特徵 $z$ 計算與正常特徵庫 $M$ 的最近距離 $a(z)=\min_{m\in M}\lVert z-m\rVert_2$；將 patch 分數雙線性放大、再以 $\sigma=2$ 的 Gaussian 平滑成熱圖。融合時，各分支用正常 validation 熱圖像素的中位數 $q_{50}$ 與 $q_{99.5}-q_{50}$ 校正：$\hat a=\operatorname{clip}((a-q_{50})/(q_{99.5}-q_{50}),0,5)$，分母下限為 $10^{-8}$。兩張校正熱圖等權平均；影像分數另對各分支的 validation 影像分數做同樣校正後等權平均。DINOv2 熱圖在融合前使用 $\sigma=4$ 平滑。這些規則由正常 validation 固定，沒有用公開瑕疵標籤選融合權重。

## 資料

本案只取 [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) 的三類，不宣稱完整八類成績。資料稽核記錄如下；[逐類稽核](results/data_audit.json)隨 repo 保留。

| 類別 | Train 正常 | Validation 正常 | Public 瑕疵影像／場景 | Public 正常影像／物件 |
|---|---:|---:|---:|---:|
| Can | 412 | 46 | 90／15 | 72／12 |
| Sheet Metal | 137 | 19 | 90／15 | 24／4 |
| Vial | 291 | 41 | 105／15 | 35／5 |

## 新照明成果

三類等權 macro；AU-PRO 在各方法的 resized grid 上以相同規則計算。誤報與漏檢使用正常 validation 設定的門檻。原始表見[方法總表](results/summary/final_method_macro.csv)與[各類結果](results/summary/final_method_by_category.csv)。

Image AUROC 衡量正常與瑕疵影像的排序，與單一警報門檻無關。AU-PRO@5% FPR 衡量像素定位時，在指定假陽性率範圍內的區域重疊。誤報率和漏檢率則是在正常 validation 決定的固定門檻上計算，會隨門檻移動。

| 方法 | Image AUROC ↑ | AU-PRO@5% FPR ↑ | 誤報率 ↓ | 漏檢率 ↓ |
|---|---:|---:|---:|---:|
| Square PatchCore-style 512 | 0.654 | 0.263 | **13.9%** | 63.0% |
| Train-only exposure augmentation | 0.694 | 0.294 | 24.4% | 46.7% |
| 保留長寬比 PatchCore-style h512 | 0.797 | 0.387 | 27.2% | 39.6% |
| 固定 DINOv2，sigma=4 | 0.758 | 0.408 | 25.6% | 41.8% |
| 正常校正後等權融合 | **0.798** | **0.472** | 23.9% | **38.5%** |

![原始與保留長寬比的比較](docs/img/direct_generalization_comparison.png)

Square 到最佳 aspect 版本的 image AUROC 增加 0.143；按 object ID 成組 bootstrap 的 95% CI 是 **[+0.044, +0.251]**，見[配對表](results/summary/paired_bootstrap_square_vs_aspect.csv)。這不是只改一個 resize 開關：相同 1024 bank／每圖 16 候選時，保留比例使 AUROC `0.654 → 0.727`，AU-PRO `0.263 → 0.387`；再增至 2048 bank／32 候選才到 0.797，見[容量消融](results/summary/capacity_aspect_ablation_macro.csv)。

| 類別 | Square image AUROC | Aspect image AUROC | Aspect AU-PRO |
|---|---:|---:|---:|
| Can | 0.512 | **0.557** | 0.114 |
| Sheet Metal | 0.740 | **0.887** | 0.350 |
| Vial | 0.709 | **0.946** | 0.698 |

Can 的細小瑕疵、包裝紋理與反光仍混在一起；0.557 是接近隨機排序的失敗結果。等權融合使 Sheet Metal 與 Vial 升到 0.905、0.959，Can 卻降至 **0.530**。融合對 macro AUROC 的配對差值只有 `+0.001 [-0.028, +0.032]`；它主要改善定位和整體警報取捨，不能宣稱提高 ranking 已得到統計支持。見[融合配對表](results/summary/paired_bootstrap_aspect_vs_fusion.csv)。

等權 image-score 融合的逐類固定門檻結果如下。Can 的誤報與 Vial 的漏檢，都比 macro 平均更值得注意。

| 類別 | Image AUROC | 誤報率 | 漏檢率 | Public 正常物件數 |
|---|---:|---:|---:|---:|
| Can | 0.530 | 46.7% | 44.0% | 12 |
| Sheet Metal | 0.905 | 25.0% | 16.0% | 4 |
| Vial | 0.959 | 0% | 55.6% | 5 |

![五種方法的跨類比較](docs/img/final_cross_method_comparison.png)

### AUROC 之外的警報門檻

Aspect PatchCore 的 image ranking 固定後，門檻從 validation 95th percentile 改為 validation maximum，新照明誤報率 `27.2% → 14.4%`，漏檢率也從 `39.6% → 50.0%`；AUROC 仍是 0.797。這是警報成本交換，不是模型辨識能力提高。[操作點表](results/patchcore/operating_points_macro.csv)保留全部設定。

Sheet Metal 的[後續研究](docs/sheet_metal.md)使用 **pixel-map 融合的最大值**作影像警報分數，與上表的 image-score 融合不同。該研究另行檢查固定門檻、少量瑕疵標籤校正，以及完全未見照明的留出測試；兩種融合分數不可直接當成同一操作點比較。

### 目標正常資料適應

另從每類留一個 Target 正常 object ID 及其全部照明作適應，並從評估排除。於同一留出集，無適應 image AUROC 0.803、誤報率 25.8%；Target-normal memory 變成 0.794、16.1%，降低誤報但降低 ranking 並增加漏檢。MMD、DANN 受限仿射 adapter 與無適應幾乎一樣。另一次無標籤 Target 20% object-ID 的 robust Sinkhorn 實驗，配對新照明誤報率 `25.0% → 19.3%`，漏檢 `43.8% → 46.9%`。這些是**不同留出集**，只能各自與同表的 no-adapt 比，不可直接和上方完整 public 表相減。[Target-normal 表](results/adaptation/few_normal_macro.csv)及[Sinkhorn split](results/adaptation/robust_sinkhorn_split_manifest.json)可供查核。

## 重現

從官方頁面取得 Can、Sheet Metal、Vial，將原有檔名及目錄結構放在 `data/<category>/train/good/`、`validation/good/`、`test_public/good/`、`test_public/bad/` 與 `test_public/ground_truth/bad/`。執行環境曾使用 Windows、Python 3.12、RTX 4090；CUDA/PyTorch 應依本機安裝。

PatchCore 腳本預期 `weights/wide_resnet50_2_imagenet1k_v2.pth`，內容是 [TorchVision `Wide_ResNet50_2_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html) 的 `state_dict`。DINO 腳本預期 [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) 原始碼在 `weights/torchhub/hub/facebookresearch_dinov2_main/`；其 `torch.hub.load(..., pretrained=True)` 會使用原發布者的 ViT-S/14 權重，快取由腳本設在 `weights/torchhub/`。兩者均不隨 repo 分發。第一次取得權重需連網；請核對所用版本與保存的[執行設定](results/dino/config.json)。

```bash
python -m pip install -r requirements.txt
python scripts/audit_data.py
python scripts/run_patchcore.py --variants raw --size 512 --preserve-aspect --bank-size 2048 --candidates-per-image 32 --out results/patchcore_new
python scripts/run_anomalydino.py --out results/dino_new
python scripts/run_normalized_fusion.py --pc-dir results/patchcore_new --dino-dir results/dino_new --out results/fusion_new
python scripts/paired_bootstrap.py
python -m unittest discover -s tests
```

`run_normalized_fusion.py` 會讀兩支既有的模型 bank 與完整 anomaly maps；公開 repo 只留指標與設定檔，**不能只靠目前的 `results/` 重跑融合**。要重跑，先以兩支主程式產生完整輸出，再用上面的 `--pc-dir`、`--dino-dir` 指向新輸出。原始資料、bank、maps 因體積和授權未上傳。保存的本機環境紀錄為 Python 3.12.9、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 2.5.5、anomalib 2.7.1；`requirements.txt` 不是完整 lockfile。

`paired_bootstrap.py` 可直接讀 repo 內四組逐圖 `scores.csv`，重算本文的配對信賴區間；另外保留 `run_few_normal_adapt.py` 和 `run_robust_sinkhorn.py` 對應適應實驗，重跑它們仍需資料與 PatchCore bank。

若只要核對已公開的表格、Sheet Metal 混淆矩陣與分組切分，不必下載影像或權重：

```bash
python scripts/verify_published_results.py
python -m unittest discover -s tests
```

## 限制與來源

所有數字來自 `test_public`，且 public test 在方法比較中已被檢視；官方 private 需完整八類提交，本案沒有 private 成績。AU-PRO 的 resized-grid 實作不等於官方 full-resolution private 指標。Sheet Metal 的 public 正常物件只有四個，誤報率很不穩；Can 仍未解決。沒有產線部署。[MVTec 官方頁面](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)載明資料為 CC BY-NC-SA 4.0，禁止未授權商用，本 repo 不重發影像。

Sheet Metal 的順序推論估計約 0.226 秒／張、峰值 CUDA 約 2.81 GB；數值不包含相機擷取、傳輸或現場分揀。導入前仍需更多獨立正常物件設定門檻、鎖定後的未探索測試，以及產線節拍與成本驗證。[運算紀錄](results/fusion/costs.csv)。

## 相關專案與授權

[Cross-Machine](https://github.com/Jerry-ws/Cross-Machine) 測試未見機台；[Cross-Bearing](https://github.com/Jerry-ws/Cross-Bearing) 測試新實體軸承。原創程式依 [MIT License](LICENSE) 發布；MVTec AD 2 影像仍受 CC BY-NC-SA 4.0 條款約束，MIT 不涵蓋原始影像。
