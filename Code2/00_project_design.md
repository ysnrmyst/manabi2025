# 🎯 新プロジェクト設計概略 - Code2戦略

## 📋 プロジェクト概要

### 🎯 目的
- **ゴールベース・アプローチに基づくコンサルティング**の効率化
- リスク性金融商品の取引意向が高い顧客を予測
- 販売員の訪問計画策定支援と業務効率化（工数50%削減目標）

### 🔧 技術的目標
- **適合率70%以上**: 予測「取引あり」のうち実際に取引した割合
- **再現率70%以上**: 実際の取引顧客のうち予測できた割合
- **確率スコア出力**: 0-100%の取引確率を提供

---

## 📊 データ統合戦略（従来の課題解決）

### ❌ 従来の問題点
```
Code/ 旧システム:
- train.csvのみを使用
- 限定的な特徴量（基本5項目のみ）
- 外部データとの連携なし
- 時系列情報の活用不足
```

### ✅ Code2 新戦略
```
多層データ統合アプローチ:
1. train.csv（基盤データ）
2. 適合性判定シート一覧表.csv（顧客プロファイル）
3. 約定データ一覧表.csv（取引履歴詳細）
4. 商品リスト.csv（商品特性）
5. 月次保有明細（93ファイル・時系列）
6. Nikkei.csv（市況データ・外部要因）
```

---

## 🛠️ データ前処理戦略

### 📋 **基本前処理ルール**

#### **🚫 除外データ**
```python
除外対象:
1. オンライン取引（オンライン取引フラグ = 1）
2. 積立投信の定期購入（取引コード = 2, 既存契約）
3. 自動償還・解約（取引コード = 4, 5）
→ 対面営業による能動的取引のみを予測対象とする
```

#### **📅 期間振り分けルール（重要）**
```python
# 6期間の学習・予測データ分割（Train_Term列使用）

期間1: Train_Term1 = 1でフィルタ → test_term_1 = 1で予測
├── 基準年月: 2022/3
├── 予測対象: 2022/4 - 2022/5の取引
└── 学習データ: Train_Term1 = 1の行のみ使用

期間2: Train_Term2 = 1でフィルタ → test_term_2 = 1で予測
├── 基準年月: 2022/5
├── 予測対象: 2022/6 - 2022/7の取引
└── 学習データ: Train_Term2 = 1の行のみ使用

期間3: Train_Term3 = 1でフィルタ → test_term_3 = 1で予測
├── 基準年月: 2022/7
├── 予測対象: 2022/8 - 2022/9の取引
└── 学習データ: Train_Term3 = 1の行のみ使用

期間4: Train_Term4 = 1でフィルタ → test_term_4 = 1で予測
├── 基準年月: 2022/9  
├── 予測対象: 2022/10 - 2022/11の取引
└── 学習データ: Train_Term4 = 1の行のみ使用

期間5: Train_Term5 = 1でフィルタ → test_term_5 = 1で予測
├── 基準年月: 2022/11
├── 予測対象: 2022/12 - 2023/1の取引
└── 学習データ: Train_Term5 = 1の行のみ使用

期間6: Train_Term6 = 1でフィルタ → test_term_6 = 1で予測
├── 基準年月: 2023/1
├── 予測対象: 2023/2 - 2023/3の取引
└── 学習データ: Train_Term6 = 1の行のみ使用

⚠️ 重要: Train_Term列により各期間の学習データが既に分割済み
⚠️ 各Train_Term列は該当期間の基準年月以前のデータのみ含有
```

#### **🔄 目的変数定義**
```python
# y = 1の条件（OR条件）
y = 1 if (
    翌月_購入 == 1 OR 
    翌月_売却 == 1 OR 
    翌々月_購入 == 1 OR 
    翌々月_売却 == 1
) else 0

# 対面取引のみ対象
# オンライン取引は除外済み
```

### 🗃️ **データ統合前処理手順**

#### **ステップ1: 基盤データ準備**
```python
1. train.csv読み込み
   ├── オンライン取引除外フィルタ適用
   ├── Train_Term1～6列による期間分割
   └── 基本特徴量抽出

2. test.csv読み込み  
   ├── test_term_1～6列による期間分割
   └── 予測対象ID確認
```

#### **ステップ2: 外部データ統合**
```python
3. 適合性判定シート統合
   ├── 顧客ID軸でのJOIN
   ├── 最新の適合性情報選択
   └── 投資経験スコア算出

4. 約定データ統合
   ├── 基準年月以前のデータのみ使用
   ├── 取引履歴集計・パターン分析  
   └── 対面取引のみ抽出

5. 商品リスト統合
   ├── 商品名軸でのJOIN
   ├── リスクカテゴリ情報付与
   └── 商品特性スコア算出

6. 月次保有明細統合
   ├── 基準年月以前の93ファイルから該当月選択
   ├── 顧客ID×基準年月軸でJOIN
   └── 時系列特徴量算出

7. Nikkei.csv統合
   ├── 基準年月対応の市況データ選択
   ├── 日次→月次集計
   └── 市況指標算出
```

#### **ステップ3: 時系列整合性確保**
```python
# データリーケージ防止チェック（Train_Term列活用）
for period in range(1, 7):
    # 期間別学習データ抽出
    train_term_col = f'Train_Term{period}'
    period_train_data = train_df[train_df[train_term_col] == 1]
    
    # 対応するテストデータ抽出
    test_term_col = f'test_term_{period}'
    period_test_data = test_df[test_df[test_term_col] == 1]
    
    # Train_Term列により時系列整合性は保証済み
    # 各Train_Term列は対応する基準年月以前のデータのみ含有
    print(f"期間{period}: 学習{len(period_train_data)}件, 予測{len(period_test_data)}件")
```

---

## 🗂️ データソース詳細分析

### 📈 **1. train.csv（基盤）**
```python
基本特徴量:
- 取得価額、時価価額、評価損益
- 住所コード、投資方針
- 期間分割フラグ（train_term_1～6）
- 目的変数（y: 翌月/翌々月取引有無）
```

### 👤 **2. 適合性判定シート一覧表.csv（顧客特性強化）**
```python
追加可能特徴量:
- 顧客年齢
- 投資経験（9種類の商品別）
- 勧誘記録の具体性（1-5段階）
- 内管追加説明指示、上司同席、親族同席
→ 顧客リスク許容度・投資経験プロファイル構築
```

### 💼 **3. 約定データ一覧表.csv（取引行動詳細）**
```python
高度特徴量生成:
- 取引頻度・パターン分析
- 売却損益実績・投資判断力
- ゴール設定・ロスカット設定率
- 取引金額規模・変動パターン
- 最終取引からの経過日数
→ 取引行動プロファイル・投資嗜好分析
```

### 🏢 **4. 商品リスト.csv（商品親和性）**
```python
商品特性マッチング:
- リスクカテゴリ別投資傾向
- 通貨別（JPY/USD/AUD）リスク選好
- 勧誘留意商品（高齢者制限）対応
- 解約手数料率に対する感度
→ 顧客×商品適合性スコア
```

### 📅 **5. 月次保有明細（93ファイル・時系列宝庫）**
```python
時系列特徴量（月次変化）:
- ポートフォリオ構成変化率
- 評価損益推移・回復パターン
- 積立投資継続状況
- 保有期間・回転率分析
- 季節性・市況連動性
→ 動的投資行動・市況反応パターン
```

### 📈 **6. Nikkei.csv（市況データ・外部要因）**
```python
市況連動特徴量:
- 日経平均変動率（日次・月次）
- 市況トレンド（上昇・下降・横ばい）
- ボラティリティ指標
- 市況vs個人損益の乖離度
- 市況反転タイミング指標
→ 市況連動投資行動・逆張り/順張り分析
```

---

## 🏗️ Code2 アーキテクチャ設計

### 📁 **ファイル構成計画**
```
Code2/
├── 00_project_design.md              # 本設計書
├── 01_data_integration.py            # 多層データ統合
├── 02_feature_engineering_advanced.py # 高度特徴量生成
├── 03_baseline_comprehensive.py      # 包括的ベースライン
├── 04_model_selection.py             # モデル比較・選定
├── 05_hyperparameter_optimization.py # パラメータ最適化
├── 06_model_evaluation.py            # 性能評価・検証
├── 07_prediction_pipeline.py         # 本番予測パイプライン
└── utils/
    ├── data_loader.py                # データ読み込み共通
    ├── feature_utils.py              # 特徴量操作共通
    └── model_utils.py                # モデル操作共通
```

### 🔄 **データフロー設計（統計的選定込み）**
```
ステップ1: データ統合（前処理込み）
├── train.csv（オンライン除外+Train_Term列分割） → 基盤データ
├── 適合性判定シート（最新情報選択） → 顧客プロファイル拡張  
├── 約定データ（対面取引+時系列フィルタ） → 取引履歴特徴量
├── 商品リスト（商品特性付与） → 商品親和性特徴量
├── 月次保有明細（基準年月以前93ファイル） → 時系列特徴量
└── Nikkei.csv（期間対応市況データ） → 市況連動特徴量

ステップ2: 特徴量エンジニアリング（60+候補特徴量生成）
├── 基本特徴量（従来5項目）
├── 顧客特性特徴量（年齢・経験・態度）
├── 取引行動特徴量（頻度・規模・損益）
├── 商品親和性特徴量（リスク・通貨・カテゴリ）
├── 時系列特徴量（トレンド・季節性・変動）
└── 市況連動特徴量（日経変動・ボラティリティ・乖離）

ステップ2.5: 統計的特徴量選定（NEW!）
├── 統計的有意性検定（t検定・カイ二乗検定・Mann-Whitney U）
├── Bonferroni多重比較補正
├── 効果量算出（Cohen's d・Cramér's V）
├── 多重共線性チェック（VIF）
└── 最終特徴量セット確定（20-30特徴量）

ステップ3: モデル学習・評価
├── ベースライン（ロジスティック回帰）
├── 候補モデル（RandomForest・LightGBM・XGBoost）
├── ハイパーパラメータ最適化（Optuna）
└── 時系列クロスバリデーション

ステップ4: 本番運用
├── 期間別予測（train_term_1～6対応）
├── 確率スコア出力（0-100%）
└── sample_submit.csv生成
```

---

## 🎯 特徴量設計戦略

### 📊 **統計的特徴量選定（第一段階）**

#### **🔬 統計的有意性検定による特徴量選定**
```python
目的: 
- y=0（取引なし）とy=1（取引あり）で統計的に有意な差がある特徴量のみ採用
- 偶然の差ではなく、真に予測に寄与する特徴量を厳選
- Google Colaboratory環境での効率的な統計分析

統計手法:
1. 連続値特徴量: t検定（正規分布）/ Mann-Whitney U検定（非正規分布）
2. カテゴリカル特徴量: カイ二乗検定
3. 多重比較補正: Bonferroni補正（Type I エラー制御）
4. 有意水準: p < 0.05（Bonferroni補正後）

実装フロー:
ステップ1: 全特徴量候補生成（60+項目）
ステップ2: 各特徴量でy=0 vs y=1の分布比較
ステップ3: 適切な統計検定実行
ステップ4: p値計算・Bonferroni補正
ステップ5: 有意な特徴量のみ選定
ステップ6: 効果量（Cohen's d, Cramér's V）算出
ステップ7: 最終特徴量セット確定
```

#### **📈 統計的特徴量選定プロセス**
```python
# Google Colaboratory実装想定

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency
import seaborn as sns
import matplotlib.pyplot as plt

def statistical_feature_selection(df, target_col='y'):
    """
    統計的有意性に基づく特徴量選定
    """
    results = []
    
    for feature in feature_candidates:
        if is_continuous(feature):
            # 連続値: t検定 or Mann-Whitney U検定
            group0 = df[df[target_col] == 0][feature].dropna()
            group1 = df[df[target_col] == 1][feature].dropna()
            
            # 正規性検定
            if is_normal_distributed(group0, group1):
                stat, p_value = stats.ttest_ind(group0, group1)
                test_type = 't-test'
            else:
                stat, p_value = stats.mannwhitneyu(group0, group1)
                test_type = 'Mann-Whitney U'
            
            # 効果量（Cohen's d）
            effect_size = cohens_d(group0, group1)
            
        else:
            # カテゴリカル: カイ二乗検定
            contingency_table = pd.crosstab(df[feature], df[target_col])
            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
            test_type = 'Chi-square'
            
            # 効果量（Cramér's V）
            effect_size = cramers_v(contingency_table)
        
        results.append({
            'feature': feature,
            'test_type': test_type,
            'p_value': p_value,
            'effect_size': effect_size
        })
    
    # Bonferroni補正
    results_df = pd.DataFrame(results)
    results_df['p_value_corrected'] = results_df['p_value'] * len(results)
    results_df['significant'] = results_df['p_value_corrected'] < 0.05
    
    # 有意な特徴量を効果量順にソート
    significant_features = results_df[results_df['significant']].sort_values('effect_size', ascending=False)
    
    return significant_features

# 可視化
def plot_feature_analysis(df, feature, target_col='y'):
    """
    特徴量の分布とy=0/1での差を可視化
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 分布比較
    df[df[target_col] == 0][feature].hist(alpha=0.7, label='y=0', ax=axes[0])
    df[df[target_col] == 1][feature].hist(alpha=0.7, label='y=1', ax=axes[0])
    axes[0].legend()
    axes[0].set_title(f'{feature} - Distribution Comparison')
    
    # Box plot
    sns.boxplot(data=df, x=target_col, y=feature, ax=axes[1])
    axes[1].set_title(f'{feature} - Box Plot by Target')
    
    plt.tight_layout()
    plt.show()
```

#### **🎯 特徴量カテゴリ別検定戦略**
```python
A. 基本特徴量（5項目）
├── 取得価額・時価価額・評価損益: t検定/Mann-Whitney U
├── 住所コード: カイ二乗検定
└── 投資方針: カイ二乗検定

B. 顧客プロファイル特徴量
├── 年齢: t検定/Mann-Whitney U
├── 投資経験スコア: t検定/Mann-Whitney U
├── 勧誘記録具体性: Mann-Whitney U
└── 同席率: カイ二乗検定

C. 取引行動特徴量
├── 取引頻度・金額: t検定/Mann-Whitney U
├── 損益実績: t検定/Mann-Whitney U
├── 設定率: カイ二乗検定
└── 取引パターン: カイ二乗検定

D. 時系列特徴量
├── 資産変化率: t検定/Mann-Whitney U
├── 取引活発度: t検定/Mann-Whitney U
└── トレンド指標: t検定/Mann-Whitney U

E. 市況連動特徴量  
├── 日経変動率: t検定/Mann-Whitney U
├── 市況相関: t検定/Mann-Whitney U
└── 逆張り指標: t検定/Mann-Whitney U
```

#### **📋 選定基準・閾値**
```python
採用基準:
1. p値（Bonferroni補正後）< 0.05
2. 効果量: 
   - Cohen's d > 0.2（小効果以上）
   - Cramér's V > 0.1（小効果以上）
3. 欠損率 < 30%
4. 多重共線性チェック（VIF < 10）

期待される選定結果:
- 候補60+特徴量 → 統計的有意20-30特徴量
- 各カテゴリから均等に選定
- 解釈可能性と予測力のバランス
```

### 🔍 **カテゴリ別特徴量マップ（統計検定後）**

#### **A. 顧客プロファイル特徴量**
```python
# 基本属性
- 年齢、住所コード、投資方針

# 投資経験スコア（重み付き合計）
- 投資信託・債券・株式・保険等の経験
- 経験多様性指数

# 投資態度特徴量
- 勧誘記録具体性（コミュニケーション品質）
- 上司同席率（慎重性指標）
- 親族同席率（家族関与度）
```

#### **B. 取引行動特徴量**
```python
# 取引頻度・パターン
- 月次取引回数（購入・売却別）
- 取引間隔の平均・分散
- 連続取引月数・休止期間

# 取引規模・金額
- 平均取引金額・最大取引金額
- 取引金額の変動係数
- 累積取引金額・残高比

# 投資判断・損益実績
- 売却時損益率（平均・分散）
- 利確・損切りタイミング分析
- ゴール・ロスカット設定率
```

#### **C. 商品親和性特徴量**
```python
# リスク選好
- 高リスク商品比率
- 通貨分散度（JPY/USD/AUD）
- 新商品採用率

# 保有行動
- 平均保有期間
- 商品回転率
- 積立投資継続率
```

#### **D. 時系列特徴量（月次保有明細活用）**
```python
# ポートフォリオ動態
- 資産構成変化率（過去3/6/12ヶ月）
- 評価損益変動パターン
- 新規投資・売却タイミング

# トレンド特徴量
- 資産残高成長率
- 取引活発度推移
- リスク許容度変化
```

#### **E. 市況連動特徴量（Nikkei.csv活用）**
```python
# 日経平均指標
- 日次変動率（当日・過去7/30日平均）
- 月次騰落率・年初来騰落率
- 移動平均乖離率（25日・75日）

# 市況トレンド
- 上昇/下降/横ばいトレンド判定
- トレンド継続期間・転換点検出
- ボラティリティ指数（標準偏差ベース）

# 顧客行動vs市況
- 個人損益vs日経騰落の相関
- 市況逆張り指標（下落時購入傾向）
- 市況追随指標（上昇時購入傾向）
- 市況変動感応度（取引頻度への影響）
```

---

## 📊 モデル開発戦略

### 🎯 **段階的アプローチ**

#### **フェーズ1: 統計的ベースライン確立**
```python
モデル: ロジスティック回帰
特徴量: 統計的有意性検定をパスした20-30特徴量
目標: AUC 0.65以上（統計的根拠のある基準点）
```

#### **フェーズ2: 特徴量重要度分析**
```python
モデル: RandomForest  
特徴量: 統計的有意特徴量セット
目標: AUC 0.70以上 + 特徴量重要度ランキング
```

#### **フェーズ3: 高精度モデル**
```python
モデル: LightGBM/XGBoost
特徴量: 統計的有意性 + モデルベース重要度の上位特徴量
目標: AUC 0.75以上（実用レベル達成）
```

#### **フェーズ4: 最適化・実装**
```python
手法: Optuna ハイパーパラメータ最適化
評価: 時系列クロスバリデーション
目標: 適合率・再現率 70%以上達成
```

---

## ⚡ 実装優先順位

### 🚀 **高優先（即時着手）**
1. **01_data_integration.py**: 6データソース統合基盤（Google Colabで貼り付け実行）
2. **02_feature_engineering_advanced.py**: 包括的特徴量生成（60+候補作成）
3. **02.5_statistical_feature_selection.py**: 統計的特徴量選定（NEW!）
4. **03_baseline_comprehensive.py**: 統計的根拠ベースライン

### 🔄 **中優先（並行開発）**
5. **04_model_selection.py**: モデル比較システム
6. **utils/ 共通ライブラリ**: 再利用可能モジュール

### 🎯 **最終優先（最適化）**
7. **05_hyperparameter_optimization.py**: 精度最大化
8. **06_model_evaluation.py**: 厳密性能評価
9. **07_prediction_pipeline.py**: 本番システム

---

## 📈 期待効果・KPI

### 🎯 **技術指標**
- **AUC**: 0.65 → 0.75+ (15%向上)
- **適合率**: 70%以上（空振り30%以下）
- **再現率**: 70%以上（取りこぼし30%以下）

### 💼 **ビジネス指標**
- **工数削減**: 50%以上（リスト作成1日→0.5日）
- **訪問効率**: 適中率向上による成約率アップ
- **年間効果**: 2.25億円コスト削減（500名販売員）

### 🔍 **品質指標**
- **特徴量数**: 5項目 → 20-30項目（統計的有意性保証）
- **データ活用**: 単一ソース → 6層統合
- **時系列対応**: 静的 → 動的予測（93ヶ月分+市況連動）
- **科学的根拠**: 経験則 → 統計的有意性検定ベース

---

## 🚨 リスク・制約事項

### ⚠️ **技術リスク**
- 93ファイル+市況データ処理によるメモリ・計算負荷
- 時系列データの欠損・不整合
- 統計的多重比較による第一種過誤リスク
- 市況データと顧客データの時間軸整合
- Google Colaboratory実行時間制限

### 📋 **対策方針**
- 効率的データパイプライン設計
- ロバストな前処理・検証機能（オンライン除外・期間分割自動化）
- Bonferroni補正による統計的厳密性確保
- 時系列整合性チェック機能の実装
- Google Colab向けメモリ効率化・分割処理

---

## 🎊 まとめ

Code2プロジェクトは、従来の限定的なtrain.csvアプローチから、**6層データ統合による包括的予測システム**への進化を目指します。

特に**統計的有意性検定による特徴量選定**を第一段階とし、**月次保有明細93ファイル + Nikkei.csv市況データ**から科学的根拠のある特徴量セットを構築します。

**目標**: 統計的厳密性を保持しつつAUC 0.75+、適合率・再現率70%以上を達成し、販売員の業務効率化と「ゴールベース・アプローチ」の実践支援を実現する。

**革新点**: 経験則ではなく統計的有意性に基づく特徴量選定により、Google Colaboratory環境でも再現可能な高精度予測システムを構築。
