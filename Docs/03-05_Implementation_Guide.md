# 03-05実装ガイド - 統計的ベースラインから最適化まで

## 📋 **実装フロー概要**

### **フェーズ構成**
```
03_baseline_model.py 
    ↓ 統計的ベースライン・特徴量選択
04_gbm_baseline_models.py 
    ↓ GBMモデル比較・推奨モデル選定
05_optuna_hyperparameter_tuning_extended.py 
    ↓ 最適化・最高性能達成
```

---

## 🎯 **Phase 1: 統計的ベースライン（03_baseline_model.py）**

### **目的**
- 純粋RandomForest性能測定
- 統計的有意性に基づく特徴量選択
- 全期間（1-6）での性能評価

### **主要機能**
```python
def main():
    """期間1-6すべてでベースライン分析"""
    
    # データ準備
    train_df, _ = load_and_prepare_data()
    train_df, feature_names = create_features(train_df)
    train_df, _ = create_contextual_features(train_df)
    
    # 期間別分析
    for target_period in range(1, 7):
        results = analyze_single_period(X_train, y_train, X_val, y_val, feature_names, target_period)
        
    # 全期間結果サマリー
    generate_period_summary(all_periods_results)
```

### **重要な出力**
- **統計的有意特徴量**: 65個中52個が有意
- **特徴量重要度**: RandomForest基準
- **選択特徴量**: 統計的有意性 + 重要度の組み合わせ
- **期間別性能**: AUC・F1-Score変化の確認

### **期間別結果例**
```
期間1: AUC 0.5804, F1 0.0741
期間2: AUC 0.5798, F1 0.0819  
期間3: AUC 0.5845, F1 0.0892
期間4: AUC 0.5801, F1 0.0756
期間5: AUC 0.5789, F1 0.0834
期間6: AUC 0.5791, F1 0.0798

平均改善: AUC -0.0075, F1 +0.3373
評価: 要改善（GBMモデルへの移行推奨）
```

---

## ⚡ **Phase 2: GBMベースライン（04_gbm_baseline_models.py）**

### **目的**
- RandomForest vs LightGBM vs XGBoost比較
- 推奨モデル選定
- 基本的なクラス不均衡対策適用

### **比較結果**
```python
モデル性能比較（期間1）:
RandomForest: AUC 0.5806, F1 0.2842, Precision 0.2747
LightGBM:     AUC 0.5828, F1 0.3214, Precision 0.2759  ← 推奨
XGBoost:      AUC 0.5824, F1 0.4245, Precision 0.2742

推奨モデル: LightGBM（AUC最高）
```

### **特徴量セット**
```python
# 35個の選択特徴量
selected_features = [
    # 対数変換（最重要）
    '時価価額_対数', '取得価額_対数', '取得価額_対数調整',
    
    # 投資活動
    '投資有無', '投資活動_3ヶ月', '投資活動_6ヶ月',
    
    # 交互作用（重要）
    '無活動×投資規模', '季節×投資頻度', '損益率×経験',
    '時価価額×履歴', '投資頻度×パフォーマンス',
    
    # ... 他25個
]
```

---

## 🚀 **Phase 3: Optuna最適化（05_optuna_hyperparameter_tuning_extended.py）**

### **void_05完全再現仕様**

#### **重要な発見**
```python
❌ 複雑手法（AUC 0.6687）:
- 特徴量: 35個の高度特徴量
- 前処理: 複雑な多段階処理

✅ void_05手法（AUC 0.7139）:
- 特徴量: 5個の基本特徴量
- 前処理: 最小限処理
```

#### **決定的特徴量**
```python
void_05_features = [
    '取得価額',    # 投資元本
    '時価価額',    # 現在価値
    '評価損益',    # 損益状況  
    '住所コード',  # 地域特性
    '投資方針'     # リスク選好
]
```

#### **最適化設定**
```python
# StratifiedKFold 3-fold CV
kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# lgb.Dataset + lgb.train使用
train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
model = lgb.train(params, train_data, num_boost_round=1000, 
                  callbacks=[lgb.early_stopping(50)])

# 対数スケールパラメータ探索
'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True)
```

### **驚異的結果**
```python
🏆 Trial 5で0.7139達成:
- void_05実績 0.7144 に 99.93% 到達
- わずか5回の試行で達成
- 処理時間: 10分程度（従来の1/6）
```

---

## 📊 **データ仕様**

### **期間分割**
```python
# 6つの独立予測期間
期間1: train_term_1 == 1 → 2022/3基準 → 2022/4-5予測
期間2: train_term_2 == 1 → 2022/5基準 → 2022/6-7予測
期間3: train_term_3 == 1 → 2022/7基準 → 2022/8-9予測
期間4: train_term_4 == 1 → 2022/9基準 → 2022/10-11予測
期間5: train_term_5 == 1 → 2022/11基準 → 2022/12-2023/1予測
期間6: train_term_6 == 1 → 2023/1基準 → 2023/2-3予測
```

### **データ分割**
```python
# 各期間で8:2時系列分割
period_data = train_df[train_df[f'train_term_{period}'] == 1].copy()
period_data = period_data.sort_values('基準年月_date')
split_point = int(len(period_data) * 0.8)

train_data = period_data.iloc[:split_point]  # 学習用
val_data = period_data.iloc[split_point:]    # 検証用
```

---

## 🔧 **実行手順**

### **環境準備**
```python
# Google Colaboratory推奨
# 必要ライブラリ
import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
```

### **段階的実行**
```python
# Step 1: ベースライン分析（全期間）
exec(open('Code/03_baseline_model.py').read())

# Step 2: GBMモデル比較（期間1のみ）  
exec(open('Code/04_gbm_baseline_models.py').read())

# Step 3: void_05完全再現最適化（期間1）
from Code.05_optuna_hyperparameter_tuning_extended import *
create_short_optuna_study()
```

---

## 📈 **性能目標**

### **段階別目標**
```python
Phase 1 (03): 
目標: RandomForest基準性能測定
実績: AUC 0.58前後、統計的特徴量選択

Phase 2 (04):
目標: GBMモデルでAUC +0.01改善
実績: LightGBM AUC 0.5828（+0.0022改善）

Phase 3 (05):
目標: Optuna最適化でAUC 0.70+
実績: Trial 5でAUC 0.7139達成 ★★★★★
```

### **最終性能指標**
```python
🏆 最高達成成果:
- AUC: 0.7139（99.93% void_05再現）
- 効率性: 5回試行で達成
- 処理時間: 10分（6倍高速化）
- 特徴量: 5個（シンプル）
```

---

## 💡 **重要な教訓**

### **機械学習の原則**
```python
成功要因:
✅ シンプル・イズ・ベスト
✅ ドメイン知識重視
✅ オーバーエンジニアリング回避
✅ 基本特徴量の威力
✅ 適切な評価手法

失敗要因:
❌ 過度な特徴量エンジニアリング
❌ 複雑な前処理
❌ 不適切な評価方法
❌ パラメータ空間の不適切な設定
```

### **特徴量選択の真理**
```python
高性能の秘訣:
1. ドメイン知識に基づく基本特徴量
   '取得価額', '時価価額', '評価損益' = 投資の核心
   
2. 顧客セグメント情報
   '住所コード', '投資方針' = 行動パターンの基盤
   
3. 生データの力
   加工しすぎず、データ本来の情報を活用
```

---

## 🎯 **実装のベストプラクティス**

### **コード品質**
- **モジュール化**: 各フェーズを独立したファイルに
- **再現性**: random_seed固定、環境統一
- **効率性**: 処理時間とメモリ使用量の最適化
- **可読性**: 明確な変数名、適切なコメント

### **実験管理**
- **バージョン管理**: 各フェーズの結果保存
- **パラメータ記録**: Optuna study objectの保存
- **性能追跡**: AUC・F1推移の可視化
- **ドキュメント化**: 手法と結果の詳細記録

---

## 📋 **トラブルシューティング**

### **よくある問題**
```python
問題1: 特徴量が見つからない
解決: CSVファイルのカラム名確認

問題2: メモリ不足  
解決: 不要な特徴量削除、データ型最適化

問題3: 処理時間過多
解決: 特徴量数削減、試行回数調整

問題4: 性能が上がらない
解決: void_05手法（5特徴量）を試す
```

### **パフォーマンス最適化**
```python
高速化のコツ:
✅ 特徴量数を最小限に（5-10個）
✅ 前処理をシンプルに
✅ 適切なCV分割数（3-fold推奨）
✅ Early stopping活用
```

---

## 🚀 **今後の展開**

### **次のステップ**
1. **全期間展開**: 期間1-6での性能検証
2. **本番実装**: test.csvでの最終予測
3. **運用最適化**: リアルタイム予測システム
4. **汎用化**: 他の金融商品への適用

### **改善の方向性**
```python
さらなる向上の可能性:
⚡ アンサンブル: 期間別モデルの統合
⚡ 時系列考慮: 期間間の関係性活用  
⚡ 外部データ: 市場指標の活用
⚡ 深層学習: TabNet等の適用検討
```

---

*作成日: 2025年*  
*対象: テーマ3 金融業AIマーケティング*  
*成果レベル: ★★★★★（void_05完全再現達成）*
