# Sheet Metal：從排名分數到警報門檻

[English](sheet_metal.en.md)

本頁是 MVTec AD 2 Sheet Metal 的後續分析，只使用 `test_public`。它與三類主實驗共用固定的 PatchCore-style、DINOv2 特徵與正常資料校正，但以**等權 pixel-map 融合的最大值**作影像警報分數；主 README 的 0.905 Sheet Metal AUROC 使用另一個 image-score 融合定義。兩者不能當作同一模型分數直接相減。

## 固定模型，檢查操作點

在完整的新照明 public set，pixel-map 融合的 image AUROC 是 **0.958**，AU-PRO@5% FPR 是 **0.468**。使用原照明正常 validation 所定的門檻，20 張新照明正常影像有 4 張誤報，75 張瑕疵影像有 5 張漏檢：FPR **20.0%**、FNR **6.67%**。正常影像只來自 **4 個獨立物件**，因此 20 張重拍不能視為 20 個獨立正常樣本。完整計數見[混淆矩陣](../results/sheet_metal/selected_confusion_matrices.csv)。

![門檻與方法的取捨](../results/sheet_metal/fewshot_pareto.png)

只移動這個固定模型的門檻，也無法在同一批 public 影像上同時達到 FPR ≤10% 和 FNR ≤10%。這是使用所有 public label 的**事後診斷**，不是可部署的選門檻方法。

## 少量標籤校正

另以 5 個瑕疵 scene 作 support、3 個作 validation、7 個作 final test；同一 scene 的各種照明永遠在同一組。正常物件則分為 1 個 support、1 個 validation、2 個 test。12 組預先固定的抽樣都納入平均，loss 與門檻只由 validation 選。

5-shot 熱圖摘要 head（Focal + ranking）在這 12 組的平均 FPR 是 **10.0%**、FNR 是 **15.0%**；只有 **2/12** 組同時符合雙 10%。它降低誤報，代價是多漏掉瑕疵，且尚無穩定達標證據。這是重疊抽樣的平均，不能與上段完整 public set 的 20.0%／6.67% 當作同一批獨立樣本做顯著性比較。[方法表](../results/sheet_metal/final_method_table.csv)、[12 組逐 fold 指標](../results/sheet_metal/fewshot/fold_metrics.csv)、[分組清單](../results/sheet_metal/fewshot/grouped_splits.csv)與[協議](../results/sheet_metal/fewshot/protocol.json)可核對。

![12 組抽樣的低誤報結果](../results/sheet_metal/fewshot_low_fpr_ci.png)

## 完全未見的照明

最後把一種照明條件連同 test scene、test normal object 一起留出。每個條件用 12 個 seeds，共 60 folds；5-shot head 的平均 AUROC 仍有 **0.957**，固定規則的 FPR 卻升至 **27.5%**、FNR **19.5%**。因此混合照明抽樣下的 10%／15%，不能外推到新照明條件。固定 0-shot 模型在五個條件的 AUROC 各為 0.967–0.983，但每個條件僅有 4 張正常影像。[鎖定協議](../results/sheet_metal/unseen_lighting/locked_protocol.json)、[逐 fold 結果](../results/sheet_metal/unseen_lighting/five_shot_double_holdout_folds.csv)、[切分清單](../results/sheet_metal/unseen_lighting/five_shot_split_manifest.csv)與[逐圖預測](../results/sheet_metal/unseen_lighting/five_shot_test_predictions.csv)均隨 repo 公開。

![未見照明的逐類錯誤](../results/sheet_metal/unseen_lighting/five_shot_double_holdout_by_condition.png)

每個 double-holdout fold 只有 2 張正常 test 影像，單 fold FPR 只能以 50 個百分點跳動。60 folds 又重複使用同一批物件；區間只能描述這些抽樣的變動，不能當成大量獨立工廠樣本的不確定性。

## 導入前還缺什麼

目前是公開資料的離線分析，public label 在多輪研究中已被檢視。沒有官方 private 分數，也沒有產線部署。Sheet Metal 的順序推論估計約 **0.226 秒／張**、峰值 CUDA 約 **2.81 GB**；這不包含擷取、傳輸與分揀。下一步需要更多獨立的新照明正常物件來設定門檻，並在鎖定協議後用未探索的資料量測誤報、漏檢與節拍。資料集的 [CC BY-NC-SA 4.0 條款](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)也不允許未授權商用。

本 repo 只放分析所需的表格、切分、預測與圖。原始影像、模型 bank、完整 anomaly maps 及本機延伸實驗的第三方依賴未公開，因此這些檔案能**核對已報結果**，不能單獨重訓延伸模型。執行 `python scripts/verify_published_results.py` 可核對主要計數與分組規則。
