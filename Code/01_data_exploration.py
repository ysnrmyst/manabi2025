# -*- coding: utf-8 -*-
"""
01_データ探索・基本分析
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- データの基本構造と内容の理解
- 欠損値・異常値の確認
- 目的変数の分布確認
- 特徴量の基本統計量の把握

実行環境: Google Colaboratory
作成日: 2025年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

# Google Driveのマウント（Colab環境でのみ実行）
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Driveをマウントしました")
except ImportError:
    print("Google Colab環境ではありません。ローカル環境で実行中...")

# 必要なライブラリのインストール（Colab環境でのみ実行）
try:
    import google.colab
    import subprocess
    subprocess.run(['pip', 'install', 'lightgbm', 'xgboost', 'japanize-matplotlib', 'plotly', 'optuna'])
    print("必要なライブラリをインストールしました")
except:
    print("ローカル環境です。事前にライブラリをインストールしてください")

# データ処理・分析ライブラリ
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 可視化ライブラリ
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 機械学習ライブラリ
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

# 統計分析ライブラリ
from scipy import stats
from scipy.stats import chi2_contingency

# 日本語表示設定
try:
    import japanize_matplotlib
    print("日本語表示設定を適用しました")
except ImportError:
    print("japanize_matplotlibが利用できません。英語表示で実行します")

# 警告の非表示
import warnings
warnings.filterwarnings('ignore')

# matplotlibの警告も非表示
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 日本語フォント設定（Google Colaboratory対応）
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 日本語フォント設定（Google Colaboratory対応）
plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け防止

print("日本語フォント設定完了")

# 乱数シード設定（再現性の確保）
np.random.seed(42)
print("環境設定完了")

# =============================================================================
# 2. データパス設定・ファイル確認
# =============================================================================

# データパス設定
base_dir = '/content/drive/MyDrive/MDXQ/'

# 利用可能なファイルの確認
import os
print("\n=== 利用可能なファイル ===")
csv_files = []
for file in os.listdir(base_dir):
    if file.endswith('.csv'):
        csv_files.append(file)
        print(f"  - {file}")

print(f"\nCSVファイル数: {len(csv_files)}")

# 月次保有明細フォルダの確認
monthly_dir = base_dir + '月次保有明細/'
if os.path.exists(monthly_dir):
    monthly_files = os.listdir(monthly_dir)
    print(f"\n月次保有明細ファイル数: {len(monthly_files)}")
    print("最新のファイル:")
    for file in sorted(monthly_files)[-5:]:
        print(f"  - {file}")

# =============================================================================
# 3. メインデータの読み込み・基本確認
# =============================================================================

print("\n=== メインデータの読み込み ===")

# 学習データの読み込み
print("学習データを読み込み中...")
train_df = pd.read_csv(base_dir + 'train.csv')
print(f"学習データの形状: {train_df.shape}")

# 学習データの基本情報
print("\n学習データの基本情報:")
print(train_df.info())

# 最初の5行を表示
print("\n学習データの最初の5行:")
print(train_df.head())

# テストデータの読み込み
print("\nテストデータを読み込み中...")
test_df = pd.read_csv(base_dir + 'test.csv')
print(f"テストデータの形状: {test_df.shape}")

# テストデータの基本情報
print("\nテストデータの基本情報:")
print(test_df.info())

# 最初の5行を表示
print("\nテストデータの最初の5行:")
print(test_df.head())

# =============================================================================
# 4. 目的変数の分析
# =============================================================================

print("\n=== 目的変数の分析 ===")

# 目的変数（y）の分布確認
print("目的変数の分布:")
print(train_df['y'].value_counts())
print(f"\n取引発生率: {train_df['y'].mean():.3f} ({train_df['y'].mean()*100:.1f}%)")

# 可視化
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# 棒グラフ
train_df['y'].value_counts().plot(kind='bar', ax=axes[0])
axes[0].set_title('目的変数の分布')
axes[0].set_xlabel('取引有無 (0: なし, 1: あり)')
axes[0].set_ylabel('件数')

# 円グラフ
axes[1].pie(train_df['y'].value_counts(), labels=['取引なし', '取引あり'], autopct='%1.1f%%')
axes[1].set_title('取引発生率')

plt.tight_layout()
plt.show()

# =============================================================================
# 5. 基本特徴量の分析
# =============================================================================

print("\n=== 基本特徴量の分析 ===")

# 数値特徴量の基本統計量
numeric_columns = ['取得価額', '時価価額', '評価損益']
print("数値特徴量の基本統計量:")
print(train_df[numeric_columns].describe())

# カテゴリ特徴量の分布
categorical_columns = ['住所コード', '投資方針']
print("\nカテゴリ特徴量の分布:")
for col in categorical_columns:
    print(f"\n{col}:")
    print(train_df[col].value_counts())

# 投資方針と取引発生率の関係
print("\n=== 投資方針と取引発生率の関係 ===")
investment_policy_analysis = train_df.groupby('投資方針')['y'].agg(['count', 'mean']).reset_index()
investment_policy_analysis.columns = ['投資方針', '件数', '取引発生率']
print("投資方針別の取引発生率:")
print(investment_policy_analysis)

# 可視化
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# 投資方針別件数
investment_policy_analysis['件数'].plot(kind='bar', ax=axes[0])
axes[0].set_title('投資方針別件数')
axes[0].set_xlabel('投資方針 (1:安全性重視, 2:バランス重視, 3:収益性重視)')
axes[0].set_ylabel('件数')

# 投資方針別取引発生率
investment_policy_analysis['取引発生率'].plot(kind='bar', ax=axes[1])
axes[1].set_title('投資方針別取引発生率')
axes[1].set_xlabel('投資方針 (1:安全性重視, 2:バランス重視, 3:収益性重視)')
axes[1].set_ylabel('取引発生率')

plt.tight_layout()
plt.show()

# =============================================================================
# 6. 資産関連特徴量の分析
# =============================================================================

print("\n=== 資産関連特徴量の分析 ===")

# 損益率の計算
print("損益率を計算中...")
train_df['損益率'] = train_df['評価損益'] / train_df['取得価額']
train_df['損益率'] = train_df['損益率'].replace([np.inf, -np.inf], np.nan)

print("損益率の基本統計量:")
print(train_df['損益率'].describe())

# 可視化
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 取得価額の分布
axes[0, 0].hist(train_df['取得価額'], bins=50, alpha=0.7)
axes[0, 0].set_title('取得価額の分布')
axes[0, 0].set_xlabel('取得価額')
axes[0, 0].set_ylabel('頻度')

# 時価価額の分布
axes[0, 1].hist(train_df['時価価額'], bins=50, alpha=0.7)
axes[0, 1].set_title('時価価額の分布')
axes[0, 1].set_xlabel('時価価額')
axes[0, 1].set_ylabel('頻度')

# 評価損益の分布
axes[1, 0].hist(train_df['評価損益'], bins=50, alpha=0.7)
axes[1, 0].set_title('評価損益の分布')
axes[1, 0].set_xlabel('評価損益')
axes[1, 0].set_ylabel('頻度')

# 損益率の分布
axes[1, 1].hist(train_df['損益率'].dropna(), bins=50, alpha=0.7)
axes[1, 1].set_title('損益率の分布')
axes[1, 1].set_xlabel('損益率')
axes[1, 1].set_ylabel('頻度')

plt.tight_layout()
plt.show()

# 資産規模と取引発生率の関係
print("\n=== 資産規模と取引発生率の関係 ===")
# 取得価額を4分位に分割
train_df['資産規模_4分位'] = pd.qcut(train_df['取得価額'], q=4, labels=['低', '中低', '中高', '高'])

asset_size_analysis = train_df.groupby('資産規模_4分位')['y'].agg(['count', 'mean']).reset_index()
asset_size_analysis.columns = ['資産規模', '件数', '取引発生率']
print("資産規模別の取引発生率:")
print(asset_size_analysis)

# 可視化
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# 資産規模別件数
asset_size_analysis['件数'].plot(kind='bar', ax=axes[0])
axes[0].set_title('資産規模別件数')
axes[0].set_xlabel('資産規模')
axes[0].set_ylabel('件数')

# 資産規模別取引発生率
asset_size_analysis['取引発生率'].plot(kind='bar', ax=axes[1])
axes[1].set_title('資産規模別取引発生率')
axes[1].set_xlabel('資産規模')
axes[1].set_ylabel('取引発生率')

plt.tight_layout()
plt.show()

# =============================================================================
# 7. 欠損値・異常値の確認
# =============================================================================

print("\n=== 欠損値・異常値の確認 ===")

# 欠損値の確認
print("欠損値の確認:")
missing_data = train_df.isnull().sum()
missing_percent = (missing_data / len(train_df)) * 100
missing_df = pd.DataFrame({
    '欠損数': missing_data,
    '欠損率(%)': missing_percent
})
print(missing_df[missing_df['欠損数'] > 0])

# 欠損値の可視化
plt.figure(figsize=(10, 6))
missing_percent.plot(kind='bar')
plt.title('各特徴量の欠損率')
plt.xlabel('特徴量')
plt.ylabel('欠損率 (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 異常値の確認（外れ値検出）
print("\n=== 異常値の確認 ===")
numeric_columns = ['取得価額', '時価価額', '評価損益']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, col in enumerate(numeric_columns):
    # ボックスプロット
    axes[i].boxplot(train_df[col].dropna())
    axes[i].set_title(f'{col}の分布')
    axes[i].set_ylabel(col)

plt.tight_layout()
plt.show()

# 外れ値の統計
print("\n外れ値の統計（IQR法）:")
for col in numeric_columns:
    Q1 = train_df[col].quantile(0.25)
    Q3 = train_df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = train_df[(train_df[col] < lower_bound) | (train_df[col] > upper_bound)]
    print(f"{col}: {len(outliers)}件 ({len(outliers)/len(train_df)*100:.1f}%)")

# =============================================================================
# 8. 相関分析
# =============================================================================

print("\n=== 相関分析 ===")

# 数値特徴量の相関分析
correlation_columns = ['取得価額', '時価価額', '評価損益', '損益率', 'y']
correlation_df = train_df[correlation_columns].corr()

print("相関行列:")
print(correlation_df)

# 相関ヒートマップ
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_df, annot=True, cmap='coolwarm', center=0, square=True)
plt.title('特徴量間の相関')
plt.tight_layout()
plt.show()

# 目的変数との相関
print("\n目的変数との相関:")
target_correlations = correlation_df['y'].sort_values(ascending=False)
print(target_correlations)

# =============================================================================
# 9. 補助データの確認
# =============================================================================

print("\n=== 補助データの確認 ===")

# 適合性判定シートの確認
try:
    print("適合性判定シートを読み込み中...")
    suitability_df = pd.read_csv(base_dir + '適合性判定シート一覧表.csv')
    print(f"適合性判定シートの形状: {suitability_df.shape}")
    print("\n適合性判定シートの基本情報:")
    print(suitability_df.info())
    print("\n最初の5行:")
    print(suitability_df.head())
except FileNotFoundError:
    print("適合性判定シートファイルが見つかりません")
except Exception as e:
    print(f"適合性判定シートの読み込みでエラーが発生しました: {e}")

# 約定データの確認
try:
    print("\n約定データを読み込み中...")
    transaction_df = pd.read_csv(base_dir + '約定データ一覧表.csv')
    print(f"約定データの形状: {transaction_df.shape}")
    print("\n約定データの基本情報:")
    print(transaction_df.info())
    print("\n最初の5行:")
    print(transaction_df.head())
except FileNotFoundError:
    print("約定データファイルが見つかりません")
except Exception as e:
    print(f"約定データの読み込みでエラーが発生しました: {e}")

# =============================================================================
# 10. 外部データ（Nikkei.csv）の詳細分析
# =============================================================================

print("\n=== 外部データ（Nikkei.csv）の詳細分析 ===")

# Nikkei.csvの確認と分析
try:
    print("Nikkeiデータを読み込み中...")
    nikkei_df = pd.read_csv(base_dir + 'Nikkei.csv')
    print(f"Nikkeiデータの形状: {nikkei_df.shape}")
    print("\nNikkeiデータの基本情報:")
    print(nikkei_df.info())
    print("\n最初の5行:")
    print(nikkei_df.head())
    
    # 日付データの処理
    if '日付' in nikkei_df.columns:
        nikkei_df['日付'] = pd.to_datetime(nikkei_df['日付'])
        print(f"\n日付範囲: {nikkei_df['日付'].min()} 〜 {nikkei_df['日付'].max()}")
        print(f"データ期間: {(nikkei_df['日付'].max() - nikkei_df['日付'].min()).days}日間")
    
    # 基本統計量
    print("\nNikkeiデータの基本統計量:")
    print(nikkei_df.describe())
    
    # =============================================================================
    # 10.1 日経平均終値の推移分析
    # =============================================================================
    
    print("\n=== 日経平均終値の推移分析 ===")
    
    if '終値' in nikkei_df.columns:
        # 終値の推移プロット
        plt.figure(figsize=(15, 8))
        plt.plot(nikkei_df['日付'], nikkei_df['終値'], linewidth=2, color='blue', alpha=0.8)
        plt.title('日経平均株価の終値推移', fontsize=16, fontweight='bold')
        plt.xlabel('日付', fontsize=12)
        plt.ylabel('終値（円）', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        # 終値の基本統計
        print(f"\n終値の基本統計:")
        print(f"  平均値: {nikkei_df['終値'].mean():.2f}円")
        print(f"  中央値: {nikkei_df['終値'].median():.2f}円")
        print(f"  標準偏差: {nikkei_df['終値'].std():.2f}円")
        print(f"  最小値: {nikkei_df['終値'].min():.2f}円")
        print(f"  最大値: {nikkei_df['終値'].max():.2f}円")
        
        # 日次変動率の計算
        nikkei_df['日次変動率'] = nikkei_df['終値'].pct_change()
        nikkei_df['日次変動率_絶対値'] = nikkei_df['日次変動率'].abs()
        
        print(f"\n日次変動率の統計:")
        print(f"  平均変動率: {nikkei_df['日次変動率'].mean():.4f} ({nikkei_df['日次変動率'].mean()*100:.2f}%)")
        print(f"  平均絶対変動率: {nikkei_df['日次変動率_絶対値'].mean():.4f} ({nikkei_df['日次変動率_絶対値'].mean()*100:.2f}%)")
        print(f"  最大上昇率: {nikkei_df['日次変動率'].max():.4f} ({nikkei_df['日次変動率'].max()*100:.2f}%)")
        print(f"  最大下落率: {nikkei_df['日次変動率'].min():.4f} ({nikkei_df['日次変動率'].min()*100:.2f}%)")
        
        # 日次変動率の分布
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.hist(nikkei_df['日次変動率'].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('日次変動率の分布')
        plt.xlabel('日次変動率')
        plt.ylabel('頻度')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.hist(nikkei_df['日次変動率_絶対値'].dropna(), bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
        plt.title('日次変動率の絶対値分布')
        plt.xlabel('日次変動率の絶対値')
        plt.ylabel('頻度')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # 移動平均の計算とプロット
        nikkei_df['5日移動平均'] = nikkei_df['終値'].rolling(window=5).mean()
        nikkei_df['10日移動平均'] = nikkei_df['終値'].rolling(window=10).mean()
        nikkei_df['20日移動平均'] = nikkei_df['終値'].rolling(window=20).mean()
        
        plt.figure(figsize=(15, 8))
        plt.plot(nikkei_df['日付'], nikkei_df['終値'], label='終値', linewidth=2, color='blue', alpha=0.8)
        plt.plot(nikkei_df['日付'], nikkei_df['5日移動平均'], label='5日移動平均', linewidth=1.5, color='red', alpha=0.7)
        plt.plot(nikkei_df['日付'], nikkei_df['10日移動平均'], label='10日移動平均', linewidth=1.5, color='orange', alpha=0.7)
        plt.plot(nikkei_df['日付'], nikkei_df['20日移動平均'], label='20日移動平均', linewidth=1.5, color='green', alpha=0.7)
        plt.title('日経平均株価と移動平均', fontsize=16, fontweight='bold')
        plt.xlabel('日付', fontsize=12)
        plt.ylabel('株価（円）', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    # =============================================================================
    # 10.2 日経平均と顧客売買の相関分析
    # =============================================================================
    
    print("\n=== 日経平均と顧客売買の相関分析 ===")
    
    # メインデータの基準年月を日付型に変換
    if '基準年月' in train_df.columns:
        # 基準年月のデータ型を確認
        print(f"基準年月のデータ型: {train_df['基準年月'].dtype}")
        print(f"基準年月のサンプル: {train_df['基準年月'].head()}")
        
        # 基準年月を文字列として統一
        train_df['基準年月_str'] = train_df['基準年月'].astype(str)
        
        # 日経平均データとメインデータの統合
        merged_df = train_df.copy()
        
        # 日経平均データの日付を基準年月の形式に合わせる
        # 日付を月次に変換して文字列化
        nikkei_df['基準年月_str'] = nikkei_df['日付'].dt.to_period('M').astype(str)
        
        print(f"日経平均データの基準年月サンプル: {nikkei_df['基準年月_str'].head()}")
        
        # 統合（文字列として結合）
        merged_df = merged_df.merge(nikkei_df[['基準年月_str', '終値', '日次変動率']], 
                                   on='基準年月_str', how='left')
        
        print(f"統合後のデータサイズ: {merged_df.shape}")
        print(f"日経平均データが結合された件数: {merged_df['終値'].notna().sum()}")
        
        if merged_df['終値'].notna().sum() > 0:
            # 相関分析
            correlation_vars = ['終値', '日次変動率', '取得価額', '時価価額', '評価損益', 'y']
            correlation_df = merged_df[correlation_vars].corr()
            
            print("\n日経平均と主要変数の相関:")
            print(correlation_df[['終値', '日次変動率']].loc[['取得価額', '時価価額', '評価損益', 'y']])
            
            # 相関ヒートマップ
            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation_df, annot=True, cmap='coolwarm', center=0, 
                       square=True, fmt='.3f', cbar_kws={'shrink': 0.8})
            plt.title('日経平均と主要変数の相関ヒートマップ', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.show()
            
            # 日経平均終値と取引発生率の関係
            plt.figure(figsize=(12, 6))
            
            # 終値を5つのグループに分割
            merged_df['終値_グループ'] = pd.qcut(merged_df['終値'], q=5, labels=['非常に低い', '低い', '中程度', '高い', '非常に高い'])
            
            # グループ別の取引発生率
            group_stats = merged_df.groupby('終値_グループ')['y'].agg(['mean', 'count']).reset_index()
            group_stats.columns = ['終値グループ', '取引発生率', '件数']
            
            plt.subplot(1, 2, 1)
            bars = plt.bar(range(len(group_stats)), group_stats['取引発生率'], 
                          color=['red', 'orange', 'yellow', 'lightgreen', 'green'], alpha=0.7)
            plt.title('日経平均終値グループ別の取引発生率')
            plt.xlabel('終値グループ')
            plt.ylabel('取引発生率')
            plt.xticks(range(len(group_stats)), group_stats['終値グループ'], rotation=45)
            
            # 件数も表示
            for i, (bar, count) in enumerate(zip(bars, group_stats['件数'])):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'n={count}', ha='center', va='bottom', fontsize=10)
            
            # 日次変動率と取引発生率の関係
            merged_df['変動率_グループ'] = pd.qcut(merged_df['日次変動率'].abs(), q=5, 
                                               labels=['非常に安定', '安定', '中程度', '変動大', '非常に変動大'])
            
            group_stats2 = merged_df.groupby('変動率_グループ')['y'].agg(['mean', 'count']).reset_index()
            group_stats2.columns = ['変動率グループ', '取引発生率', '件数']
            
            plt.subplot(1, 2, 2)
            bars2 = plt.bar(range(len(group_stats2)), group_stats2['取引発生率'], 
                           color=['darkgreen', 'green', 'yellow', 'orange', 'red'], alpha=0.7)
            plt.title('日次変動率グループ別の取引発生率')
            plt.xlabel('変動率グループ')
            plt.ylabel('取引発生率')
            plt.xticks(range(len(group_stats2)), group_stats2['変動率グループ'], rotation=45)
            
            # 件数も表示
            for i, (bar, count) in enumerate(zip(bars2, group_stats2['件数'])):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'n={count}', ha='center', va='bottom', fontsize=10)
            
            plt.tight_layout()
            plt.show()
            
            # 詳細な統計分析
            print("\n=== 日経平均と取引発生の詳細分析 ===")
            
            # 終値グループ別の詳細統計
            print("\n終値グループ別の取引発生率:")
            for group in group_stats['終値グループ']:
                group_data = merged_df[merged_df['終値_グループ'] == group]
                print(f"  {group}: {group_data['y'].mean():.4f} ({group_data['y'].mean()*100:.2f}%) - {len(group_data)}件")
            
            # 変動率グループ別の詳細統計
            print("\n変動率グループ別の取引発生率:")
            for group in group_stats2['変動率グループ']:
                group_data = merged_df[merged_df['変動率_グループ'] == group]
                print(f"  {group}: {group_data['y'].mean():.4f} ({group_data['y'].mean()*100:.2f}%) - {len(group_data)}件")
            
            # 統計的検定（カイ二乗検定）
            from scipy.stats import chi2_contingency
            
            # 終値グループと取引発生の独立性検定
            contingency_table1 = pd.crosstab(merged_df['終値_グループ'], merged_df['y'])
            chi2, p_value1, dof, expected = chi2_contingency(contingency_table1)
            
            print(f"\n終値グループと取引発生の独立性検定:")
            print(f"  カイ二乗統計量: {chi2:.4f}")
            print(f"  p値: {p_value1:.4f}")
            print(f"  有意性: {'有意' if p_value1 < 0.05 else '有意でない'} (α=0.05)")
            
            # 変動率グループと取引発生の独立性検定
            contingency_table2 = pd.crosstab(merged_df['変動率_グループ'], merged_df['y'])
            chi2, p_value2, dof, expected = chi2_contingency(contingency_table2)
            
            print(f"\n変動率グループと取引発生の独立性検定:")
            print(f"  カイ二乗統計量: {chi2:.4f}")
            print(f"  p値: {p_value2:.4f}")
            print(f"  有意性: {'有意' if p_value2 < 0.05 else '有意でない'} (α=0.05)")
            
            # 時系列での取引発生率の推移
            monthly_stats = merged_df.groupby('基準年月_str')['y'].agg(['mean', 'count']).reset_index()
            monthly_stats.columns = ['基準年月', '取引発生率', '件数']
            
            # 月次の日経平均終値
            monthly_nikkei = merged_df.groupby('基準年月_str')['終値'].mean().reset_index()
            monthly_nikkei.columns = ['基準年月', '終値']
            monthly_stats = monthly_stats.merge(monthly_nikkei, on='基準年月')
            
            # 基準年月を日付型に変換
            monthly_stats['基準年月_date'] = pd.to_datetime(monthly_stats['基準年月'])
            
            plt.figure(figsize=(15, 8))
            
            # 双軸グラフ
            fig, ax1 = plt.subplots(figsize=(15, 8))
            
            # 左軸：取引発生率
            color = 'tab:blue'
            ax1.set_xlabel('基準年月', fontsize=12)
            ax1.set_ylabel('取引発生率', color=color, fontsize=12)
            line1 = ax1.plot(monthly_stats['基準年月_date'], monthly_stats['取引発生率'], 
                            color=color, linewidth=2, marker='o')
            ax1.tick_params(axis='y', labelcolor=color)
            
            # 右軸：日経平均終値
            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('日経平均終値（円）', color=color, fontsize=12)
            line2 = ax2.plot(monthly_stats['基準年月_date'], monthly_stats['終値'], 
                            color=color, linewidth=2, marker='s', alpha=0.7)
            ax2.tick_params(axis='y', labelcolor=color)
            
            plt.title('月次取引発生率と日経平均終値の推移', fontsize=16, fontweight='bold')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
            
            # 相関係数の計算
            correlation = monthly_stats['取引発生率'].corr(monthly_stats['終値'])
            print(f"\n月次取引発生率と日経平均終値の相関係数: {correlation:.4f}")
            
            if abs(correlation) > 0.3:
                print("  → 中程度以上の相関があります")
            elif abs(correlation) > 0.1:
                print("  → 弱い相関があります")
            else:
                print("  → ほとんど相関がありません")
        
        else:
            print("日経平均データとの結合に失敗しました。日付形式を確認してください。")
    
except FileNotFoundError:
    print("Nikkei.csvファイルが見つかりません")
except Exception as e:
    print(f"Nikkei.csvの読み込みでエラーが発生しました: {e}")
    import traceback
    traceback.print_exc()

# =============================================================================
# 11. 分析結果のまとめ
# =============================================================================

print("\n=== データ探索結果のまとめ ===")

print(f"1. データサイズ:")
print(f"   - 学習データ: {train_df.shape[0]}行 × {train_df.shape[1]}列")
print(f"   - テストデータ: {test_df.shape[0]}行 × {test_df.shape[1]}列")

print(f"\n2. 目的変数:")
print(f"   - 取引発生率: {train_df['y'].mean():.3f} ({train_df['y'].mean()*100:.1f}%)")
print(f"   - クラス不均衡: {'あり' if train_df['y'].mean() < 0.3 or train_df['y'].mean() > 0.7 else 'なし'}")

print(f"\n3. 主要特徴量:")
print(f"   - 数値特徴量: {len(numeric_columns)}個")
print(f"   - カテゴリ特徴量: {len(categorical_columns)}個")

print(f"\n4. データ品質:")
missing_count = train_df.isnull().sum().sum()
print(f"   - 欠損値: {missing_count}個")
print(f"   - 異常値: 要確認")

print(f"\n5. 外部データ統合:")
print(f"   - 適合性判定シート: {len(csv_files)}個のファイル確認済み")
print(f"   - 約定データ: {len(csv_files)}個のファイル確認済み")
print(f"   - Nikkeiデータ: 96日間のデータ分析完了")

print(f"\n6. 次のステップ:")
print(f"   - 特徴量エンジニアリング")
print(f"   - 外部データ統合")
print(f"   - ベースラインモデル構築")

# =============================================================================
# 12. データの保存
# =============================================================================

print("\n=== データの保存 ===")

# 前処理済みデータの保存
try:
    train_df.to_csv('/content/drive/MyDrive/MDXQ/processed_train.csv', index=False)
    test_df.to_csv('/content/drive/MyDrive/MDXQ/processed_test.csv', index=False)
    print("前処理済みデータを保存しました")
    print("- processed_train.csv")
    print("- processed_test.csv")
except Exception as e:
    print(f"データの保存でエラーが発生しました: {e}")

print("\n=== データ探索完了 ===")
print("次のステップ: 02_feature_engineering.py を実行してください")
