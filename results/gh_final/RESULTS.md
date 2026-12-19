# 期末專題實驗結果（定稿用）

更新：2026-12-10。這份是寫報告用的整理版，數字都對過原始檔。照時間記錄的過程（含已作廢的數字）見 `期末專題實驗結果_過程紀錄.md`。資料和檔案放在哪裡，見最後一節「資料清單」。

## 1. 設定

- **資料**：Greatest Hits（GH）。train 有 692 支影片，切成 5,440 段 8 s 片段；val 41 段；test 244 段。
- **共同的訓練設定**：三個模型都從 MMAudio-small-16k 出發，在 GH train 上 fine-tune。6,000 iterations，batch 64，lr 1e-5，lr 在第 4,000 和 5,500 步各降一次，結果取 EMA。caption 寫出主要材質（例如 "hitting wood with a stick"）。
- **三個模型**：

| 名稱 | 內容 | run |
|---|---|---|
| MMAudio | 只 fine-tune，沒有額外條件 | `gh_b1cap` |
| PAVAS | 加上 PPE 的質量、速度與分割。zero-init 已修正，物理模組學習率 ×1（論文設定）。5,440 段裡 5,377 段有物理估計，照上游設定略過其餘 63 段 | `gh_pavas_lr1` |
| PAVAS++（ours） | 加上事件條件：每一下接觸的時間、動作、材質，做成 31.25 fps 的軌跡，經 EventEncoder 加到 frame-wise adaLN。接觸軌跡是影片偵測器的機率曲線，訓練資料用 5-fold 交叉預測產生；25% 的樣本只留事件 | `gh_m3s` |

- **評估指標**（全部是客觀指標，不做真人聽測）：
  - **時序**：onset F1@50 ms，對照 GT 敲擊標註。GH 的標註比實際 onset 早約 40 ms，所以不用 25 ms。
  - **材質辨識率**：用兩個在真實 GH train 音訊上訓練的分類器判定，架構不同，當作兩位獨立評審。PaSST + LR：真實 test 視窗 63.2%，gh-test 真實錄音 57.4%。LAION-CLAP + LR：分別是 63.8% 和 48.3%。
  - **換材質淨翻轉**：材質換成目標後被判成目標的比例，扣掉沒換時本來就判成目標的比例，取六類目標材質的平均，單位是百分點。
  - **音質與同步**：FD-PaSST（越低越好）、DeSync（真實錄音是 0.49）。

## 2. 主結果：只看影片，推論時不用任何標註

PAVAS++ 的接觸時間由影片偵測器預測，每一下的材質都填 caption 的主要材質，所以三個模型拿到的資訊相同（run `gh_m3s_v_nolab`）。每個模型生成 3 個 seed，數字是 mean ± sd。

| 指標 | 真實錄音 | MMAudio | PAVAS | PAVAS++（ours） |
|---|---|---|---|---|
| 敲擊時間 F1@50 ↑ | 0.845 | 0.577±0.007 | 0.568±0.005 | **0.607±0.009** |
| 材質辨識率，PaSST ↑ | 57.4% | 40.6±1.0 | 38.8±1.8 | **50.6±1.7** |
| 材質辨識率，CLAP ↑ | 48.3% | 38.8±2.2 | 36.4±0.7 | **40.9±1.2** |
| FD-PaSST ↓ | 0 | 224.5±1.9 | 226.2±2.1 | **221.2±0.6** |
| DeSync | 0.490 | 0.307 | 0.281 | 0.355 |

**PAVAS++ 減掉基線**：先取 3 個 seed 的平均再相減。95% CI 以片段為單位配對重抽 5,000 次。

| 比較 | F1@50 | 材質，PaSST（百分點） | 材質，CLAP（百分點） |
|---|---|---|---|
| vs MMAudio | **+0.030** [+0.018, +0.042] | **+9.9** [+6.1, +13.9] | +2.1 [−0.8, +5.1]（不顯著） |
| vs PAVAS | **+0.038** [+0.026, +0.051] | **+11.7** [+7.3, +15.8] | **+4.5** [+1.1, +8.3] |
| vs PAVAS（lr ×10） | **+0.015** [+0.001, +0.030] | **+16.3** [+11.4, +21.2] | **+5.2** [+1.2, +9.1] |

**依材質數分開**（3 個 seed 平均；F1@50 / PaSST / CLAP）：

| 片段 | MMAudio | PAVAS | PAVAS（lr ×10） | PAVAS++ |
|---|---|---|---|---|
| 單一材質（139 段） | 0.530 / 46.2 / 44.5 | 0.526 / 43.1 / 40.9 | 0.548 / 41.4 / 39.4 | **0.568 / 54.5 / 46.2** |
| 多材質（105 段） | 0.628 / 33.3 / 31.4 | 0.614 / 33.3 / 30.5 | 0.638 / 25.1 / 30.8 | **0.650 / 45.4 / 34.0** |

在兩個子集裡，PaSST 材質對所有基線都顯著；時序對 MMAudio、PAVAS 都顯著，但對 PAVAS（lr ×10）在單一和多材質子集都不顯著（多材質 +0.012 [−0.010, +0.033]）。CLAP 材質只有在單一材質子集對兩個 PAVAS 顯著，其餘都不顯著。

**PAVAS 的兩種設定**：zero-init 修正後，我們先讓物理模組用 10 倍學習率（和 PAVAS++ 的事件模組相同）。這個版本的 FD 是 262.0±4.0，val loss 0.859（MMAudio 0.845）。改回論文設定（×1）後，FD 回到 226.2，val loss 0.847，材質和換材質也較好，所以主表用論文設定，×10 版本列在附表。
- ×10 版本的其他數字：F1 0.591±0.002，PaSST 34.3±0.7，CLAP 35.7±1.2，DeSync 0.349。
- 兩種設定在時序和材質上都沒有超過 MMAudio：PPE 物理條件在 GH 上沒有帶來可測得的好處。

## 3. 控制能力（只有 PAVAS++ 做得到）

### 3.1 指定敲擊時間

把 GT 標註的接觸時間當作輸入（`gh_m3b`：用 GT 接觸訓練，加 25% 只留事件的樣本）。

| 方法 | F1@50 | F1@100 | 材質（PaSST / CLAP） | FD-PaSST |
|---|---|---|---|---|
| 真實錄音 | 0.845 | 0.865 | 57.4 / 48.3 | — |
| R1 retrieval oracle（GT 接觸 + GT 材質，貼真實擊打聲） | 0.909 | 0.914 | 69.8 / — | 207.3 |
| **PAVAS++，給定接觸時間** | **0.935** | **0.940** | 41.7 / 36.4 | 220.5 |
| PAVAS++，給定接觸時間，材質 guidance w=12 | 0.929 | 0.935 | 53.7 / 42.6 | 220.4 |

- 3 個 seed：F1@50 0.933±0.002。配對 bootstrap：比 B1+cap（只 fine-tune、caption 寫材質，同 MMAudio 列）高 +0.349 [+0.314, +0.385]；比真實錄音高 +0.090 [+0.069, +0.112]；比 R1 oracle 高 +0.026 [+0.018, +0.035]。
- 換了 5 組 onset 偵測參數，排名都不變：PAVAS++（0.89–0.97）> R1 oracle > 真實錄音 > B1 > MMAudio zero-shot。

### 3.2 把敲擊移到指定時間

所有接觸往後移 0.25 s，再拿移動後的時間評分（`gh_m3`，round 1 模型）：

| 音訊 | F1@50（對移動後的時間） |
|---|---|
| **PAVAS++，給移動後的事件** | **0.856** |
| PAVAS++，原本的事件 | 0.036 |
| B1+cap | 0.063 |
| 真實錄音 | 0.074 |

拿原本的時間評分時，給移動後事件的 PAVAS++ 只剩 0.179，代表聲音確實跟著指定的時間移動了。DSP 做不到這件事，因為它沒辦法憑空生出新的敲擊。

### 3.3 換材質（六類平均淨翻轉，PaSST / CLAP）

| 方法 | 淨翻轉 |
|---|---|
| EQ 轉換（DSP） | +7.9 / +6.7 |
| MMAudio，只改 caption | +8.5 / +6.2 |
| PAVAS，只改 caption | +7.4 / +4.8（lr ×10 版本：+5.5 / +3.7） |
| **PAVAS++，只看影片，事件材質 + caption，w=12** | **+39.9 / +29.5** |
| **PAVAS++，給定接觸時間，事件材質 + caption，w=12** | **+40.2 / +34.9** |
| R1 retrieval oracle（直接貼目標材質的真實聲音） | +80 / +61.8 |

- 3 個 seed（給定接觸時間，w=12）：PaSST +41.8±1.4，CLAP +34.4±0.8。
- 各材質，只看影片 w=12（PaSST / CLAP）：

| 材質 | 淨翻轉 |
|---|---|
| cloth | +81 / +60 |
| wood | +68 / +21 |
| metal | +45 / +43 |
| water | +23 / +18 |
| rock | +16 / +35 |
| leaf | +7 / 0 |

**guidance 強度**（給定接觸時間，事件 + caption）：

| w | 材質（PaSST / CLAP） | 淨翻轉（PaSST / CLAP） | FD-PaSST |
|---|---|---|---|
| 0 | 41.7 / 36.4 | +19.5 / +16.3 | 220.5 |
| 12 | 53.7 / 42.6 | +40.2 / +34.9 | 220.4 |
| 18 | 55.4 / 46.3 | +55 / +43.5 | 227.8 |
| 24 | 64.5 / 46.3 | +62 / +51 | 241.0 |

- w=24 時 PaSST 的辨識率超過真實錄音，但 CLAP 沒有再提高，所以 w=24 多出來的分數，應該是只迎合 PaSST 的誇張音色。
- 主設定用 w=12，FD 沒有損失。
- 只看影片時，w=12 會讓 FD 從 220.5 升到 227.7（`gh_m3s_v_w12`）。

## 4. 消融：一路改進的過程

接觸時間都用 GT 標註，test 單一 seed。

| 模型 | 改動 | F1@50 | 材質（PaSST） | 淨翻轉（事件 + caption，PaSST） | FD-PaSST |
|---|---|---|---|---|---|
| MMAudio zero-shot | — | 0.240 | 19.4 | — | 329.9 |
| B1 | GH fine-tune，caption 不寫材質 | 0.586 | 29.3 | — | 224.2 |
| B1+cap | caption 寫主材質 | 0.580 | 41.7 | +8.5（只改 caption） | 223.9 |
| M3 | + 事件條件 | 0.925 | 38.4 | +12.5 | 220.1 |
| M3b | + 25% 只留事件的樣本 | 0.935 | 41.7 | +19.5 | 220.5 |
| M3b + w=12 | + 材質 guidance | 0.929 | 53.7 | +40.2 | 220.4 |

- **只留事件的樣本**：沒有這些樣本時，模型幾乎忽略事件裡的材質（因為影片和 caption 已經說明了材質）。加入後，只改事件的淨翻轉從 +5.2 提高到 +9.0。
- **材質 guidance**：條件組是「給定材質的事件」，對照組是「同樣的事件，材質換成 unknown」。接觸時間在兩組裡相同，所以 guidance 只放大材質的差異。
- **為什麼要改用偵測器訓練**：用 GT 接觸訓練的模型，推論時改餵預測的接觸，F1 只有 0.538–0.541，低於 B1；改用偵測器的機率曲線訓練（`gh_m3s`）後提高到 0.607。

## 5. 影片接觸偵測器

| 偵測器 | test F1@50 | F1@100 |
|---|---|---|
| CLIP 特徵，單一模型 | 0.595 | 0.750 |
| **CLIP 特徵，5 個 seed ensemble（採用）** | **0.622** | 0.759 |
| Synchformer 特徵，5 個 seed ensemble | 0.424 | 0.654 |

train 的接觸機率用 5-fold 交叉預測產生（train F1@50 0.555），讓模型在訓練時就看到偵測器的錯誤。

## 6. 和 retrieval 比較（音質與同步）

| 方法 | FD-PaSST ↓ | KL-PaSST ↓ | DeSync |
|---|---|---|---|
| 真實錄音 | 0 | 0 | 0.490 |
| MMAudio zero-shot | 329.9 | 2.55 | 0.378 |
| R1 oracle（GT 接觸 + GT 材質） | **207.3** | **1.05** | 0.842 |
| R1，預測接觸 | 236.3 | 1.31 | 0.930 |
| PAVAS++，給定接觸時間 | 220.5 | 1.42 | 0.431 |

R1 貼的是真實錄音，所以 FD 和 KL 比生成模型好；但它需要材質標籤，DeSync 也遠高於真實錄音，代表聲音和畫面對不太上。沒有材質標籤時，R1 的材質辨識率只剩 12%。

## 7. 限制

- 只看影片時，時序的瓶頸是接觸偵測器（F1 0.62）。給定時間時，PAVAS++ 的 F1 是 0.935。
- CLAP 評審下，PAVAS++ 的材質辨識率對 MMAudio 只高 +2.1，不顯著。
- DeSync 是 PAVAS++ 最高（0.355，MMAudio 0.307）。
- 換成 leaf 幾乎無效，兩個評審都接近 0；water 也偏弱。
- 有材質標籤時，R1 retrieval 換材質比較強（+80），FD 也比較好。

## 8. 更正紀錄

2026-12-09 晚，曾回報「PAVAS++ 只看影片 F1@50 0.684」以及同一批的 M3s 數字（FD 223.6、w=12 淨翻轉 +36.6）。那幾次評估沒有覆寫事件檔，推論時用的是人工標註的敲擊時間，因此全部作廢。本文件第 2 節的數字是重跑後的正確結果（`gh_m3s_v_nolab`、`gh_m3s_v_w12`）。

## 9. Pilot study（舊版 PAVAS++，報告中當作動機）

- 舊版 PAVAS++（v1–v11）在 VGGSound impact20 子集上，給 PAVAS 加速度、衝量、力度旋鈕。
- 旋鈕可以控制響度，velocity ×2 約 +5.7 dB/倍。但效果和 DSP 的增益 + 頻譜傾斜相當，沒有證據勝過 DSP。
- 這說明了光加連續物理量不夠，因此轉向事件條件。
- 摘要見 `research_notes/PAVAS 缺點與期末專題方向/00_our_empirical_findings.md`。權重和評估音訊備份在 `~/datasets/pavaspp_pilot/`。

## 10. 資料清單

**本地 `~/datasets/greatest_hits/feas/`**：評分與生成音訊，報告的數字都從這裡來。
- 主表：`final_seeds_{all,single,multi}.{json,log}`（3 seeds + 配對 CI），以及 `final_seeds_{passt,clap}.json`（逐片段判定）。
- 單一 seed 的總評分和換材質：`final_{passt,clap}_{all,single,multi}.json`、`final_lr1_{passt,clap}.json`。
- 消融與驗證：`seed{0,1,2}_{passt,clap}.json`、`score_w1824.json`、`score_clapjudge.json`、`score_r4*.json`、`eval_r1*.json`。
- 打分腳本：`score_final.sh`、`score_final_seeds.sh`。
- 生成音訊：`gen7/<run>/`，168 組，每組 244 段；`gen/` 是 MMAudio zero-shot 和 R1。
- 材質分類器：`clf.pkl`（PaSST）、`clf_clap.npz`（CLAP）。
- 偵測器輸出：`contact/`。

**本地 `~/datasets/pavaspp_final/`**：2026-12-10 從叢集拉回的備份。
- `weights/`：8 個 run 的 EMA 權重，各約 640–705 MB（gh_b1、gh_b1cap、gh_m3、gh_m3b、gh_m3bg、gh_m3s、gh_pavas、gh_pavas_lr1）。
- `train_logs/<run>/`：hydra 設定、訓練 log、tensorboard，可畫 loss 曲線。
- `eval_logs/{gpu7,gpu5}/`：生成 log，FD、KL、DeSync 都在 `eval/<run>.log`，另有工作清單。
- `scores_gpu7/`：round 1–3、位移測試、av-benchmark 的評分。
- `data_meta/`：split tsv、事件與敲擊標註、預測和 soft 接觸（`contact_soft/probs.npz`）、換材質用的事件檔。
- `ppe/`：train、val、test 完整的 PPE 輸出，PAVAS 訓練時用的。

**其他**
- **程式碼**：github `shangjung1012/PAVAS-plus-plus`，分支 `pavas-pp`（已 push），工具在 `tools/pavas_pp/`。
- **結果網頁**：https://gh.pavaspp-compare.pages.dev，產生器是 `tools/pavas_pp/demo/build_gh_final.py`。
- **原始資料**：GH vis-data-256，NAS `/project/data/greatest_hits/` 和本地 `~/datasets/greatest_hits/vis-data-256` 各有一份。
- **可重算、不另備份的特徵**：MMAudio 特徵和 CLIP patches（約 110 GB），在 gpu5 `/tmp/shangjung/gh/pp` 和 gpu7 `/dev/shm/shangjung/gh/pp`，可以用 `gh_prepare.py`、`gh_features.sh` 和 `clip_extract_spawn.py` 從原始資料重新產生。
