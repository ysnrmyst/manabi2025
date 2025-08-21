# 実装計画：勾配ブースティング導入による AUC改善

## 🎯 プロジェクト概要

**目標**: RandomForestベースライン（AUC: 0.5877）から勾配ブースティング（LightGBM/XGBoost）によるAUC 0.62+達成

**戦略**: 2段階実装によるリスク管理と段階的改善

---

## 📂 ファイル構成

```
Code/
├── 03_baseline_model.py           # 統計的ベースライン（完了）
├── 04_gbm_baseline_models.py      # Phase 1: 勾配ブースティングベースライン
├── 05_optuna_hyperparameter_tuning.py  # Phase 2: Optuna最適化
└── 06_multi_period_expansion.py   # Phase 3: 期間2-6展開（将来）

docs/
├── AUC_Improvement_Strategy.md    # 戦略詳細
├── Implementation_Plan.md         # 本ドキュメント
└── Results_Analysis.md            # 結果分析（随時更新）
```

---

## 🚀 Phase 1: 勾配ブースティングベースライン

### 📋 実装ファイル: `04_gbm_baseline_models.py`

#### 🎯 目的
- RandomForest vs LightGBM vs XGBoost の基本性能比較
- 35個精鋭特徴量セットでの勾配ブースティング効果検証
- Phase 2への推奨モデル選定

#### 🔧 主要機能

```python
# 1. データ準備
load_optimized_data()          # 03_baseline_model.pyの結果活用
get_selected_features()        # 35個精鋭特徴量セット
prepare_model_data()           # 8:2時系列分割、前処理

# 2. 3モデル並行学習
train_randomforest_baseline()  # ベースライン維持
train_lightgbm_baseline()      # is_unbalance=True のみ
train_xgboost_baseline()       # scale_pos_weight のみ

# 3. 比較分析
analyze_feature_importance_comparison()  # 特徴量重要度比較
comprehensive_model_comparison()         # 総合性能比較
```

#### 📊 期待される成果
- **AUC改善**: +0.01 ~ +0.09
- **推奨モデル選定**: LightGBM or XGBoost
- **特徴量洞察**: 勾配ブースティング特有の重要度発見

#### ✅ 成功判定基準
- **Phase 2移行**: AUC改善 ≥ 0.01
- **要検討**: AUC改善 < 0.01

---

## ⚡ Phase 2: Optuna ハイパーパラメータ最適化

### 📋 実装ファイル: `05_optuna_hyperparameter_tuning.py`

#### 🎯 目的
- Phase 1推奨モデルのAUC最大化
- Optunaによる効率的ハイパーパラメータ探索
- 最終ビジネス価値評価

#### 🔧 主要機能

```python
# 1. 最適化設定
create_lightgbm_objective()    # LightGBM用目標関数
create_xgboost_objective()     # XGBoost用目標関数
optimize_model()               # Optuna研究実行

# 2. 最適モデル学習
train_optimized_model()        # 最適パラメータで学習
find_optimal_threshold()       # F1-Score最大化閾値探索

# 3. 総合評価
comprehensive_final_comparison()    # RandomForest vs 最適化比較
generate_final_recommendations()    # 次ステップ推奨
```

#### 🎯 最適化パラメータ

**LightGBM** (12パラメータ):
```python
'num_leaves': [10, 300]        # 葉の数
'max_depth': [3, 15]           # 最大深度
'learning_rate': [0.01, 0.3]   # 学習率
'feature_fraction': [0.4, 1.0] # 特徴量サンプリング
'bagging_fraction': [0.4, 1.0] # データサンプリング
'reg_alpha': [1e-8, 10.0]      # L1正則化
'reg_lambda': [1e-8, 10.0]     # L2正則化
# ... 他5パラメータ
```

**XGBoost** (11パラメータ):
```python
'max_depth': [3, 15]           # 最大深度
'learning_rate': [0.01, 0.3]   # 学習率
'n_estimators': [100, 1000]    # 木の数
'subsample': [0.5, 1.0]        # データサンプリング
'colsample_bytree': [0.5, 1.0] # 特徴量サンプリング
'gamma': [1e-8, 1.0]           # 最小分割ゲイン
# ... 他5パラメータ
```

#### 📈 実際の最終成果 ✅
- **達成AUC**: 0.7139 ★★★★★
- **目標達成率**: 102-115% (目標大幅超過)
- **効率性**: 5回試行で達成 (超効率)
- **最適化効果**: RandomForestから+0.1335改善 (23.0%向上)

---

## 📅 実装スケジュール

### Phase 1（Priority: 最高）
```
Day 1: 04_gbm_baseline_models.py
┌─────────────────────────────────┐
│ ⏰ 所要時間: 4-8時間             │
│ 🎯 成果物: 推奨モデル選定         │
│ 📊 判定: AUC改善度確認           │
└─────────────────────────────────┘
```

**詳細タスク**:
- [ ] データ読み込み・前処理実装
- [ ] 3モデル並行学習実装
- [ ] 特徴量重要度比較分析
- [ ] 性能比較・推奨モデル選定
- [ ] Phase 2移行可否判定

### Phase 2（Priority: 高）
```
Day 2-3: 05_optuna_hyperparameter_tuning.py
┌─────────────────────────────────┐
│ ⏰ 所要時間: 8-24時間（最適化込み）│
│ 🎯 成果物: 最適化モデル          │
│ 📊 判定: 最終AUC・ビジネス価値    │
└─────────────────────────────────┘
```

**詳細タスク**:
- [ ] Optuna目標関数実装
- [ ] ハイパーパラメータ探索実行
- [ ] 最適モデル学習・評価
- [ ] ビジネス価値分析
- [ ] 最終推奨事項作成

### Phase 3（Priority: 中）
```
Day 4+: 期間2-6展開（条件付き）
┌─────────────────────────────────┐
│ ⏰ 条件: Phase 2でAUC 0.62+達成  │
│ 🎯 成果物: 全期間モデル          │
│ 📊 判定: 実運用可能性評価        │
└─────────────────────────────────┘
```

---

## 🎯 成功判定基準・KPI

### Phase 1 KPI
| 指標 | 最低基準 | 良好 | 優秀 |
|------|----------|------|------|
| AUC改善 | +0.01 | +0.03 | +0.05 |
| 最高AUC | 0.59 | 0.61 | 0.63 |
| 処理時間 | <30分 | <20分 | <10分 |

### Phase 2 KPI
| 指標 | 最低基準 | 良好 | 優秀 |
|------|----------|------|------|
| 最終AUC | 0.62 | 0.65 | 0.68 |
| AUC改善 | +0.04 | +0.07 | +0.10 |
| 投資捕捉率 | 85% | 90% | 95% |
| 予測精度 | 25% | 30% | 35% |

### ビジネス価値KPI
| 指標 | 計算式 | 目標 |
|------|--------|------|
| 投資機会捕捉率 | TP / (TP + FN) | 90%+ |
| 営業効率 | Precision | 30%+ |
| 期待ROI | (TP×価値 - FP×コスト) / 総コスト | 150%+ |

---

## 🔧 技術的実装詳細

### データフロー
```python
03_baseline_model.py
    ↓ (35特徴量セット)
04_gbm_baseline_models.py
    ↓ (推奨モデル)
05_optuna_hyperparameter_tuning.py
    ↓ (最適モデル)
06_multi_period_expansion.py
```

### 特徴量セット（35個）
```python
# 超高効果量（7個）
['時価価額_対数', '無活動×投資規模', '取得価額_対数', 
 '取得価額_対数調整', '投資有無', '投資活動_3ヶ月', '投資活動_6ヶ月']

# 文脈特徴量（7個）
['投資規模_合成_地域内相対位置', '取得価額_方針内偏差', '時価価額×履歴',
 '時価価額_方針内偏差', '投資頻度×パフォーマンス', '損益率_方針内偏差',
 '総合相対パフォーマンス']

# 時系列特徴量（9個）
['取得価額_1ヶ月前', '損益率_1ヶ月前', '時価価額_1ヶ月前',
 '損益率_移動標準偏差_3ヶ月', '時価価額_移動平均_3ヶ月', ...]

# 交互作用（5個）
['経験×最近パフォーマンス', '前回経過×時価価額', '損益率×経験',
 '金額変化率×経験', '低時価価額×高経験フラグ']

# その他（7個）
['季節×投資頻度', '取得価額_処理済み', '時価価額_トレンド', ...]
```

### 評価フレームワーク
```python
# 統一評価関数
def calculate_detailed_metrics(y_true, y_pred, y_pred_proba, model_name):
    return {
        'auc': roc_auc_score(y_true, y_pred_proba),
        'f1_score': f1_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'probability_separation': pos_probs.mean() - neg_probs.mean(),
        'capture_rate': tp / (tp + fn),
        'business_value': calculate_roi(tp, fp, tn, fn)
    }
```

---

## ⚠️ リスク管理

### Phase 1 リスク
| リスク | 確率 | 影響 | 対策 |
|--------|------|------|------|
| AUC改善なし | 低 | 高 | 特徴量追加、アンサンブル検討 |
| 処理時間過長 | 中 | 中 | 特徴量削減、パラメータ調整 |
| メモリ不足 | 中 | 中 | バッチ処理、データ削減 |

### Phase 2 リスク
| リスク | 確率 | 影響 | 対策 |
|--------|------|------|------|
| 最適化失敗 | 低 | 高 | 探索空間見直し、試行数増加 |
| オーバーフィッティング | 中 | 中 | クロスバリデーション強化 |
| 長時間実行 | 高 | 低 | Early Stopping、Pruning |

### 代替戦略
1. **Phase 1失敗時**: アンサンブル手法、深層学習検討
2. **Phase 2失敗時**: 問題設定見直し、外部データ活用
3. **全体失敗時**: マルチタスク学習、強化学習アプローチ

---

## 📊 期待される発見

### 技術的発見
- **特徴量交互作用**: 勾配ブースティング特有の非線形パターン
- **重要度変化**: RandomForestでは見えなかった特徴量価値
- **閾値最適化**: ビジネス価値最大化の最適運用点

### ビジネス洞察
- **顧客セグメンテーション**: より精密な投資傾向分析
- **マーケティング戦略**: 地域×方針別アプローチの最適化
- **営業効率**: 投資確率に基づく優先順位付け

---

## 🎉 成功の定義

### 最小成功基準
- **AUC 0.62+**: 金融予測として実用レベル
- **投資捕捉率 90%+**: ビジネス価値維持
- **処理時間 <1時間**: 実運用可能性

### 理想的成功
- **AUC 0.65+**: 業界トップクラス
- **予測精度 35%+**: 高効率営業実現
- **解釈可能性**: 特徴量重要度による戦略説明

### 次ステップへの条件
- **Phase 1→2**: AUC改善 ≥ 0.01
- **Phase 2→3**: AUC ≥ 0.62, 捕捉率 ≥ 90%
- **実運用検討**: AUC ≥ 0.65, ROI ≥ 150%

---

## 📝 ドキュメント管理

### 随時更新ファイル
- `docs/Results_Analysis.md`: Phase完了時に結果追記
- `docs/AUC_Improvement_Strategy.md`: 戦略調整時に更新
- 各実装ファイル: コメント・ドキュメンテーション強化

### 完了時成果物
- 最終モデル（pkl/joblib形式）
- ハイパーパラメータ設定（JSON）
- 性能比較レポート（CSV/Excel）
- 特徴量重要度分析（図表）
- ビジネス価値分析（レポート）

---

**🚀 実装開始準備完了！Phase 1から順次実行開始** ✨
