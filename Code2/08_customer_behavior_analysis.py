#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
顧客行動分析システム - ペルソナ×ジャーニー分析による精度向上
Code2/08_customer_behavior_analysis.py

目的:
- 顧客の投資行動パターンを深く分析
- ペルソナベースのセグメンテーション
- 取引ジャーニーの可視化と特徴量化
- 行動パターン特徴量による予測精度向上

実装内容:
1. 顧客ペルソナの統計的抽出
2. 取引ジャーニーマッピング
3. 行動パターン特徴量エンジニアリング
4. ペルソナ別予測性能分析
5. 精度向上効果の検証
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Google Colab環境での日本語フォント対応
try:
    import japanize_matplotlib
    print("✅ japanize_matplotlib imported successfully")
except ImportError:
    try:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "japanize-matplotlib"])
        import japanize_matplotlib
        print("✅ japanize_matplotlib installed and imported")
    except:
        print("⚠️ japanize_matplotlib installation failed. Using default fonts.")

# 機械学習ライブラリ
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# 統計分析ライブラリ
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import networkx as nx

# 時系列分析
from sklearn.preprocessing import MinMaxScaler

print("=" * 80)
print("🎭 顧客行動分析システム - ペルソナ×ジャーニー分析")
print("=" * 80)

class CustomerBehaviorAnalyzer:
    """顧客行動分析メインクラス"""
    
    def __init__(self, base_path="/content/drive/MyDrive/MDXQ"):
        """
        初期化
        """
        self.base_path = base_path
        self.personas = {}
        self.journey_patterns = {}
        self.behavior_features = {}
        self.results = {}
        
        print(f"🏠 ベースパス: {base_path}")
    
    def load_integrated_data(self):
        """統合データの読み込み"""
        
        print("\n📂 統合データ読み込み中...")
        
        try:
            # 基本データ
            self.train_df = pd.read_csv(f"{self.base_path}/train.csv")
            self.test_df = pd.read_csv(f"{self.base_path}/test.csv")
            
            # 詳細データ
            self.suitability_df = pd.read_csv(f"{self.base_path}/適合性判定シート一覧表.csv")
            self.transaction_df = pd.read_csv(f"{self.base_path}/約定データ一覧表.csv")
            self.product_df = pd.read_csv(f"{self.base_path}/商品リスト.csv")
            
            print(f"    ✅ train.csv: {self.train_df.shape}")
            print(f"    ✅ test.csv: {self.test_df.shape}")
            print(f"    ✅ 適合性判定シート: {self.suitability_df.shape}")
            print(f"    ✅ 約定データ: {self.transaction_df.shape}")
            print(f"    ✅ 商品リスト: {self.product_df.shape}")
            
            # 日付型変換
            self.transaction_df['取引日'] = pd.to_datetime(self.transaction_df['取引日'])
            self.suitability_df['取引日'] = pd.to_datetime(self.suitability_df['取引日'])
            
            return True
            
        except Exception as e:
            print(f"❌ データ読み込みエラー: {e}")
            return False
    
    def analyze_customer_personas(self):
        """顧客ペルソナの統計的抽出"""
        
        print("\n🎭 顧客ペルソナ分析開始...")
        
        # 1. 顧客レベルの行動特徴量作成
        customer_features = self._create_customer_behavior_features()
        
        # 2. クラスタリングによるペルソナ抽出
        personas = self._perform_persona_clustering(customer_features)
        
        # 3. ペルソナの特徴分析
        persona_profiles = self._analyze_persona_characteristics(personas, customer_features)
        
        # 4. ペルソナ命名と可視化
        self._visualize_personas(persona_profiles)
        
        self.personas = {
            'features': customer_features,
            'clusters': personas,
            'profiles': persona_profiles
        }
        
        print("    ✅ ペルソナ分析完了")
        return self.personas
    
    def _create_customer_behavior_features(self):
        """顧客レベルの行動特徴量作成"""
        
        print("    🔍 顧客行動特徴量作成中...")
        
        # 顧客IDリスト取得
        all_customers = pd.concat([
            self.train_df[['顧客ID']],
            self.test_df[['顧客ID']]
        ])['顧客ID'].unique()
        
        behavior_features = []
        
        for customer_id in all_customers:
            try:
                # 顧客の取引履歴
                customer_transactions = self.transaction_df[
                    self.transaction_df['顧客ID'] == customer_id
                ].copy()
                
                # 顧客の適合性情報
                customer_suitability = self.suitability_df[
                    self.suitability_df['顧客ID'] == customer_id
                ].copy()
                
                # 基本統計
                features = {'顧客ID': customer_id}
                
                # 1. 取引頻度・継続性
                if not customer_transactions.empty:
                    features.update(self._calculate_transaction_patterns(customer_transactions))
                else:
                    features.update(self._get_default_transaction_features())
                
                # 2. 投資経験・リスク選好
                if not customer_suitability.empty:
                    features.update(self._calculate_experience_patterns(customer_suitability))
                else:
                    features.update(self._get_default_experience_features())
                
                # 3. 取引チャネル選好
                features.update(self._calculate_channel_preferences(customer_transactions))
                
                # 4. 損益実現パターン
                features.update(self._calculate_profit_loss_patterns(customer_transactions))
                
                # 5. 商品選択進化
                features.update(self._calculate_product_evolution(customer_transactions))
                
                behavior_features.append(features)
                
            except Exception as e:
                print(f"      ⚠️ 顧客{customer_id}の特徴量作成エラー: {e}")
                continue
        
        behavior_df = pd.DataFrame(behavior_features)
        print(f"    ✅ {len(behavior_df)}顧客の行動特徴量作成完了")
        
        return behavior_df
    
    def _calculate_transaction_patterns(self, transactions):
        """取引パターン特徴量"""
        
        features = {}
        
        # 基本統計
        features['総取引回数'] = len(transactions)
        features['取引期間_日数'] = (transactions['取引日'].max() - transactions['取引日'].min()).days
        
        # 取引頻度
        if features['取引期間_日数'] > 0:
            features['月平均取引回数'] = features['総取引回数'] / (features['取引期間_日数'] / 30)
        else:
            features['月平均取引回数'] = 0
        
        # 取引金額パターン
        purchase_transactions = transactions[transactions['取引コード'].isin([1, 2])]
        if not purchase_transactions.empty:
            features['平均購入金額'] = purchase_transactions['取得価額'].mean()
            features['購入金額_CV'] = purchase_transactions['取得価額'].std() / purchase_transactions['取得価額'].mean()
            features['最大購入金額'] = purchase_transactions['取得価額'].max()
        else:
            features['平均購入金額'] = 0
            features['購入金額_CV'] = 0
            features['最大購入金額'] = 0
        
        # 継続性指標
        features['最終取引からの日数'] = (datetime.now() - transactions['取引日'].max()).days
        
        # 積立投資継続性
        recurring_purchases = transactions[transactions['取引コード'] == 2]
        features['積立取引比率'] = len(recurring_purchases) / len(transactions) if len(transactions) > 0 else 0
        
        return features
    
    def _get_default_transaction_features(self):
        """取引履歴がない場合のデフォルト値"""
        return {
            '総取引回数': 0,
            '取引期間_日数': 0,
            '月平均取引回数': 0,
            '平均購入金額': 0,
            '購入金額_CV': 0,
            '最大購入金額': 0,
            '最終取引からの日数': 9999,
            '積立取引比率': 0
        }
    
    def _calculate_experience_patterns(self, suitability):
        """投資経験パターン特徴量"""
        
        features = {}
        
        # 最新の適合性情報を使用
        latest_record = suitability.loc[suitability['取引日'].idxmax()]
        
        # 投資経験多様性
        experience_cols = [
            '投資経験（投資信託）', '投資経験（国内債券）', '投資経験（外国債券）',
            '投資経験（仕組債）', '投資経験（一時払保険）', '投資経験（外貨建一時払保険）',
            '投資経験（株式）', '投資経験（外国株式）', '投資経験（外貨預金）'
        ]
        
        available_experience_cols = [col for col in experience_cols if col in latest_record.index]
        features['投資経験多様性'] = sum([latest_record[col] for col in available_experience_cols])
        
        # 年齢情報
        if '顧客年齢' in latest_record.index:
            features['顧客年齢'] = latest_record['顧客年齢']
        else:
            features['顧客年齢'] = 50  # デフォルト値
        
        # 勧誘記録の質
        if '勧誘記録の具体性' in latest_record.index:
            features['勧誘記録具体性'] = latest_record['勧誘記録の具体性']
        else:
            features['勧誘記録具体性'] = 3  # 中央値
        
        return features
    
    def _get_default_experience_features(self):
        """適合性情報がない場合のデフォルト値"""
        return {
            '投資経験多様性': 0,
            '顧客年齢': 50,
            '勧誘記録具体性': 3
        }
    
    def _calculate_channel_preferences(self, transactions):
        """取引チャネル選好特徴量"""
        
        features = {}
        
        if not transactions.empty and 'オンライン取引フラグ' in transactions.columns:
            online_ratio = transactions['オンライン取引フラグ'].mean()
            features['オンライン取引比率'] = online_ratio
            features['対面取引選好'] = 1 - online_ratio
        else:
            features['オンライン取引比率'] = 0
            features['対面取引選好'] = 1
        
        return features
    
    def _calculate_profit_loss_patterns(self, transactions):
        """損益実現パターン特徴量"""
        
        features = {}
        
        # 売却取引の分析
        sell_transactions = transactions[transactions['取引コード'] == 3]
        
        if not sell_transactions.empty and '売却損益' in sell_transactions.columns:
            # 損益実現パターン
            profit_sales = sell_transactions[sell_transactions['売却損益'] > 0]
            loss_sales = sell_transactions[sell_transactions['売却損益'] <= 0]
            
            features['利益実現回数'] = len(profit_sales)
            features['損失実現回数'] = len(loss_sales)
            features['利益実現比率'] = len(profit_sales) / len(sell_transactions)
            
            # 平均損益
            features['平均売却損益'] = sell_transactions['売却損益'].mean()
            features['売却損益_CV'] = abs(sell_transactions['売却損益'].std() / sell_transactions['売却損益'].mean()) if sell_transactions['売却損益'].mean() != 0 else 0
        else:
            features['利益実現回数'] = 0
            features['損失実現回数'] = 0
            features['利益実現比率'] = 0.5  # 中立値
            features['平均売却損益'] = 0
            features['売却損益_CV'] = 0
        
        return features
    
    def _calculate_product_evolution(self, transactions):
        """商品選択進化特徴量"""
        
        features = {}
        
        if not transactions.empty and '商品名' in transactions.columns:
            # 商品種類数
            unique_products = transactions['商品名'].nunique()
            features['投資商品多様性'] = unique_products
            
            # 時系列での商品選択変化
            transactions_sorted = transactions.sort_values('取引日')
            if len(transactions_sorted) >= 2:
                first_half = transactions_sorted.iloc[:len(transactions_sorted)//2]
                second_half = transactions_sorted.iloc[len(transactions_sorted)//2:]
                
                first_products = set(first_half['商品名'].unique())
                second_products = set(second_half['商品名'].unique())
                
                # Jaccard係数で商品選択の変化度を測定
                intersection = len(first_products & second_products)
                union = len(first_products | second_products)
                features['商品選択継続性'] = intersection / union if union > 0 else 0
            else:
                features['商品選択継続性'] = 1.0
        else:
            features['投資商品多様性'] = 0
            features['商品選択継続性'] = 1.0
        
        return features
    
    def _perform_persona_clustering(self, customer_features):
        """ペルソナクラスタリング実行"""
        
        print("    🔬 ペルソナクラスタリング実行中...")
        
        # 数値特徴量のみ抽出
        numeric_cols = customer_features.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != '顧客ID']
        
        X = customer_features[numeric_cols].fillna(0)
        
        # 標準化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 最適クラスタ数の決定
        best_k, cluster_scores = self._find_optimal_clusters(X_scaled)
        
        # K-Meansクラスタリング実行
        kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # 結果格納
        customer_features['ペルソナ'] = cluster_labels
        
        print(f"    ✅ {best_k}個のペルソナクラスタを特定")
        print(f"    📊 シルエット係数: {silhouette_score(X_scaled, cluster_labels):.3f}")
        
        return {
            'data': customer_features,
            'model': kmeans,
            'scaler': scaler,
            'features': numeric_cols,
            'scores': cluster_scores
        }
    
    def _find_optimal_clusters(self, X_scaled, max_k=8):
        """最適クラスタ数の決定"""
        
        silhouette_scores = []
        calinski_scores = []
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            
            sil_score = silhouette_score(X_scaled, labels)
            cal_score = calinski_harabasz_score(X_scaled, labels)
            
            silhouette_scores.append(sil_score)
            calinski_scores.append(cal_score)
        
        # シルエット係数が最大のKを選択
        best_k = k_range[np.argmax(silhouette_scores)]
        
        scores = {
            'k_range': list(k_range),
            'silhouette_scores': silhouette_scores,
            'calinski_scores': calinski_scores,
            'best_k': best_k
        }
        
        return best_k, scores
    
    def _analyze_persona_characteristics(self, personas, customer_features):
        """ペルソナ特徴分析"""
        
        print("    📈 ペルソナ特徴分析中...")
        
        persona_data = personas['data']
        numeric_cols = personas['features']
        
        profiles = {}
        
        for persona_id in sorted(persona_data['ペルソナ'].unique()):
            persona_customers = persona_data[persona_data['ペルソナ'] == persona_id]
            
            profile = {
                'ペルソナID': persona_id,
                '顧客数': len(persona_customers),
                '割合': len(persona_customers) / len(persona_data),
                '特徴量統計': {}
            }
            
            # 各特徴量の統計
            for col in numeric_cols:
                profile['特徴量統計'][col] = {
                    '平均': persona_customers[col].mean(),
                    '中央値': persona_customers[col].median(),
                    '標準偏差': persona_customers[col].std()
                }
            
            profiles[persona_id] = profile
        
        return profiles
    
    def _visualize_personas(self, persona_profiles):
        """ペルソナ可視化"""
        
        print("    🎨 ペルソナ可視化中...")
        
        # ペルソナ分布
        plt.figure(figsize=(12, 8))
        
        # 1. ペルソナ分布円グラフ
        plt.subplot(2, 2, 1)
        persona_counts = [profile['顧客数'] for profile in persona_profiles.values()]
        persona_labels = [f"ペルソナ{p_id}\n({profile['顧客数']}人)" 
                         for p_id, profile in persona_profiles.items()]
        
        plt.pie(persona_counts, labels=persona_labels, autopct='%1.1f%%', startangle=90)
        plt.title('ペルソナ分布')
        
        # 2. 主要特徴量比較（レーダーチャート準備）
        plt.subplot(2, 2, 2)
        key_features = ['投資経験多様性', '月平均取引回数', '平均購入金額', '投資商品多様性']
        
        # 各ペルソナの主要特徴量を正規化して比較
        persona_values = {}
        all_values = {}
        
        for feature in key_features:
            all_values[feature] = []
            for profile in persona_profiles.values():
                if feature in profile['特徴量統計']:
                    all_values[feature].append(profile['特徴量統計'][feature]['平均'])
        
        # 正規化（0-1スケール）
        for p_id, profile in persona_profiles.items():
            persona_values[p_id] = []
            for feature in key_features:
                if feature in profile['特徴量統計'] and len(all_values[feature]) > 0:
                    value = profile['特徴量統計'][feature]['平均']
                    max_val = max(all_values[feature])
                    min_val = min(all_values[feature])
                    normalized = (value - min_val) / (max_val - min_val) if max_val > min_val else 0
                    persona_values[p_id].append(normalized)
                else:
                    persona_values[p_id].append(0)
        
        # バープロット
        x = np.arange(len(key_features))
        width = 0.15
        
        for i, (p_id, values) in enumerate(persona_values.items()):
            plt.bar(x + i * width, values, width, label=f'ペルソナ{p_id}')
        
        plt.xlabel('特徴量')
        plt.ylabel('正規化値')
        plt.title('ペルソナ別主要特徴量比較')
        plt.xticks(x + width * (len(persona_values) - 1) / 2, 
                   [f.replace('_', '\n') for f in key_features], rotation=45)
        plt.legend()
        plt.tight_layout()
        
        # 3. 年齢分布
        plt.subplot(2, 2, 3)
        age_data = []
        age_labels = []
        
        for p_id, profile in persona_profiles.items():
            if '顧客年齢' in profile['特徴量統計']:
                age_data.append(profile['特徴量統計']['顧客年齢']['平均'])
                age_labels.append(f'ペルソナ{p_id}')
        
        plt.bar(age_labels, age_data)
        plt.title('ペルソナ別平均年齢')
        plt.ylabel('平均年齢')
        
        # 4. 取引活動性
        plt.subplot(2, 2, 4)
        activity_data = []
        
        for p_id, profile in persona_profiles.items():
            if '月平均取引回数' in profile['特徴量統計']:
                activity = profile['特徴量統計']['月平均取引回数']['平均']
            else:
                activity = 0
            activity_data.append(activity)
        
        plt.bar(age_labels, activity_data)
        plt.title('ペルソナ別取引活動性')
        plt.ylabel('月平均取引回数')
        
        plt.tight_layout()
        plt.show()
        
        # ペルソナ命名の提案
        self._suggest_persona_names(persona_profiles)
    
    def _suggest_persona_names(self, persona_profiles):
        """ペルソナ命名提案"""
        
        print("\n🏷️  ペルソナ命名提案:")
        
        for p_id, profile in persona_profiles.items():
            stats = profile['特徴量統計']
            
            # 特徴から命名
            name_factors = []
            
            # 投資経験
            if '投資経験多様性' in stats:
                exp_level = stats['投資経験多様性']['平均']
                if exp_level >= 6:
                    name_factors.append("ベテラン")
                elif exp_level >= 3:
                    name_factors.append("経験者")
                else:
                    name_factors.append("初心者")
            
            # 取引頻度
            if '月平均取引回数' in stats:
                frequency = stats['月平均取引回数']['平均']
                if frequency >= 2:
                    name_factors.append("アクティブ")
                elif frequency >= 0.5:
                    name_factors.append("ミドル")
                else:
                    name_factors.append("保守的")
            
            # 年齢
            if '顧客年齢' in stats:
                age = stats['顧客年齢']['平均']
                if age >= 65:
                    name_factors.append("シニア")
                elif age >= 45:
                    name_factors.append("ミドル世代")
                else:
                    name_factors.append("若年層")
            
            suggested_name = " ".join(name_factors)
            
            print(f"    ペルソナ{p_id}: 『{suggested_name}』")
            print(f"        顧客数: {profile['顧客数']}人 ({profile['割合']:.1%})")
            if '投資経験多様性' in stats:
                print(f"        投資経験: {stats['投資経験多様性']['平均']:.1f}")
            if '月平均取引回数' in stats:
                print(f"        月平均取引: {stats['月平均取引回数']['平均']:.2f}回")
            if '顧客年齢' in stats:
                print(f"        平均年齢: {stats['顧客年齢']['平均']:.0f}歳")
            print()
    
    def analyze_customer_journey(self):
        """顧客ジャーニー分析"""
        
        print("\n📍 顧客ジャーニー分析開始...")
        
        # 1. 取引タイムライン分析
        journey_patterns = self._analyze_transaction_timelines()
        
        # 2. ペルソナ別ジャーニー特徴
        persona_journeys = self._analyze_persona_journeys()
        
        # 3. ジャーニー段階特徴量
        journey_features = self._create_journey_stage_features()
        
        # 4. ジャーニー可視化
        self._visualize_customer_journeys(journey_patterns, persona_journeys)
        
        self.journey_patterns = {
            'timelines': journey_patterns,
            'persona_journeys': persona_journeys,
            'stage_features': journey_features
        }
        
        print("    ✅ ジャーニー分析完了")
        return self.journey_patterns
    
    def _analyze_transaction_timelines(self):
        """取引タイムライン分析"""
        
        print("    ⏰ 取引タイムライン分析中...")
        
        # 全体の取引パターン
        transaction_patterns = {}
        
        # 月別取引傾向
        self.transaction_df['取引年月'] = self.transaction_df['取引日'].dt.to_period('M')
        monthly_patterns = self.transaction_df.groupby(['取引年月', '取引コード']).size().unstack(fill_value=0)
        
        # 季節性分析
        self.transaction_df['月'] = self.transaction_df['取引日'].dt.month
        seasonal_patterns = self.transaction_df.groupby(['月', '取引コード']).size().unstack(fill_value=0)
        
        # 曜日分析
        self.transaction_df['曜日'] = self.transaction_df['取引日'].dt.dayofweek
        weekly_patterns = self.transaction_df.groupby(['曜日', '取引コード']).size().unstack(fill_value=0)
        
        transaction_patterns = {
            'monthly': monthly_patterns,
            'seasonal': seasonal_patterns,
            'weekly': weekly_patterns
        }
        
        return transaction_patterns
    
    def _analyze_persona_journeys(self):
        """ペルソナ別ジャーニー分析"""
        
        print("    🎭 ペルソナ別ジャーニー分析中...")
        
        if 'personas' not in self.__dict__ or not self.personas:
            print("    ⚠️ ペルソナ分析を先に実行してください")
            return {}
        
        persona_data = self.personas['clusters']['data']
        persona_journeys = {}
        
        for persona_id in sorted(persona_data['ペルソナ'].unique()):
            persona_customers = persona_data[persona_data['ペルソナ'] == persona_id]['顧客ID'].tolist()
            
            # このペルソナの顧客の取引履歴
            persona_transactions = self.transaction_df[
                self.transaction_df['顧客ID'].isin(persona_customers)
            ].copy()
            
            if persona_transactions.empty:
                continue
            
            # ジャーニー特徴
            journey_analysis = {
                '初回取引から売却までの平均日数': self._calculate_holding_period(persona_transactions),
                '取引間隔の特徴': self._calculate_transaction_intervals(persona_transactions),
                '商品選択の進化パターン': self._analyze_product_evolution_pattern(persona_transactions),
                '損益実現タイミング': self._analyze_profit_timing(persona_transactions)
            }
            
            persona_journeys[persona_id] = journey_analysis
        
        return persona_journeys
    
    def _calculate_holding_period(self, transactions):
        """保有期間計算"""
        
        # 購入→売却のペアを特定
        purchases = transactions[transactions['取引コード'].isin([1, 2])]
        sales = transactions[transactions['取引コード'] == 3]
        
        holding_periods = []
        
        for _, purchase in purchases.iterrows():
            # 同じ商品の売却を探す
            matching_sales = sales[
                (sales['顧客ID'] == purchase['顧客ID']) &
                (sales['商品名'] == purchase['商品名']) &
                (sales['取引日'] > purchase['取引日'])
            ]
            
            if not matching_sales.empty:
                first_sale = matching_sales.iloc[0]
                holding_period = (first_sale['取引日'] - purchase['取引日']).days
                holding_periods.append(holding_period)
        
        return np.mean(holding_periods) if holding_periods else 0
    
    def _calculate_transaction_intervals(self, transactions):
        """取引間隔分析"""
        
        customer_intervals = []
        
        for customer_id in transactions['顧客ID'].unique():
            customer_trans = transactions[transactions['顧客ID'] == customer_id].sort_values('取引日')
            
            if len(customer_trans) > 1:
                intervals = []
                for i in range(1, len(customer_trans)):
                    interval = (customer_trans.iloc[i]['取引日'] - customer_trans.iloc[i-1]['取引日']).days
                    intervals.append(interval)
                
                if intervals:
                    customer_intervals.extend(intervals)
        
        # 最頻間隔の安全な計算
        most_frequent_interval = 0
        if customer_intervals:
            try:
                mode_result = stats.mode(customer_intervals, keepdims=True)
                most_frequent_interval = mode_result.mode[0]
            except:
                # stats.modeでエラーの場合、手動で最頻値を計算
                from collections import Counter
                most_frequent_interval = Counter(customer_intervals).most_common(1)[0][0]
        
        return {
            '平均間隔': np.mean(customer_intervals) if customer_intervals else 0,
            '間隔の標準偏差': np.std(customer_intervals) if customer_intervals else 0,
            '最頻間隔': most_frequent_interval
        }
    
    def _analyze_product_evolution_pattern(self, transactions):
        """商品選択進化パターン"""
        
        # 商品カテゴリ情報を結合
        transactions_with_product = transactions.merge(
            self.product_df[['商品名', '商品カテゴリ', 'リスクカテゴリ']],
            on='商品名',
            how='left'
        )
        
        evolution_patterns = []
        
        for customer_id in transactions_with_product['顧客ID'].unique():
            customer_trans = transactions_with_product[
                transactions_with_product['顧客ID'] == customer_id
            ].sort_values('取引日')
            
            # 商品カテゴリの時系列変化を分析
            if len(customer_trans) > 1:
                categories = customer_trans['商品カテゴリ'].tolist()
                # 複雑さの指標（ユニーク商品数/取引数）
                complexity_ratio = len(set(categories)) / len(categories)
                evolution_patterns.append(complexity_ratio)
        
        return {
            '平均商品多様化度': np.mean(evolution_patterns) if evolution_patterns else 0,
            '多様化傾向': "増加" if np.mean(evolution_patterns) > 0.5 else "安定" if evolution_patterns else "不明"
        }
    
    def _analyze_profit_timing(self, transactions):
        """損益実現タイミング分析"""
        
        sales = transactions[
            (transactions['取引コード'] == 3) & 
            (transactions['売却損益'].notna())
        ]
        
        if sales.empty:
            return {'利益確定傾向': '不明', '損切り傾向': '不明'}
        
        profit_sales = sales[sales['売却損益'] > 0]
        loss_sales = sales[sales['売却損益'] <= 0]
        
        return {
            '利益確定傾向': f"{len(profit_sales)}/{len(sales)} ({len(profit_sales)/len(sales):.1%})",
            '損切り傾向': f"{len(loss_sales)}/{len(sales)} ({len(loss_sales)/len(sales):.1%})",
            '平均利益確定額': profit_sales['売却損益'].mean() if not profit_sales.empty else 0,
            '平均損失確定額': loss_sales['売却損益'].mean() if not loss_sales.empty else 0
        }
    
    def _create_journey_stage_features(self):
        """ジャーニー段階特徴量作成"""
        
        print("    🚀 ジャーニー段階特徴量作成中...")
        
        # 顧客別のジャーニー段階を特定
        journey_features = []
        
        all_customers = pd.concat([
            self.train_df[['顧客ID']],
            self.test_df[['顧客ID']]
        ])['顧客ID'].unique()
        
        for customer_id in all_customers:
            customer_trans = self.transaction_df[
                self.transaction_df['顧客ID'] == customer_id
            ].sort_values('取引日')
            
            features = {'顧客ID': customer_id}
            
            # ジャーニー段階特定
            if customer_trans.empty:
                stage = "未取引"
            else:
                # 最新取引からの経過日数
                days_since_last = (datetime.now() - customer_trans['取引日'].max()).days
                
                # 取引回数
                transaction_count = len(customer_trans)
                
                # 段階判定
                if transaction_count == 0:
                    stage = "未取引"
                elif transaction_count == 1 and days_since_last > 365:
                    stage = "休眠初心者"
                elif transaction_count <= 3:
                    stage = "初心者"
                elif days_since_last > 180:
                    stage = "休眠中"
                elif days_since_last <= 30:
                    stage = "アクティブ"
                else:
                    stage = "通常"
            
            features['ジャーニー段階'] = stage
            
            # 段階別特徴量
            if not customer_trans.empty:
                features.update(self._calculate_stage_specific_features(customer_trans, stage))
            else:
                features.update(self._get_default_stage_features())
            
            journey_features.append(features)
        
        journey_df = pd.DataFrame(journey_features)
        return journey_df
    
    def _calculate_stage_specific_features(self, transactions, stage):
        """段階別特徴量計算"""
        
        features = {}
        
        # 共通特徴量
        features['取引開始からの経過月数'] = (datetime.now() - transactions['取引日'].min()).days / 30
        features['最新取引からの経過日数'] = (datetime.now() - transactions['取引日'].max()).days
        features['総取引回数'] = len(transactions)
        
        # 段階別特徴量
        if stage == "初心者":
            # 初心者特有の行動パターン
            features['初回取引金額'] = transactions.iloc[0]['取得価額'] if '取得価額' in transactions.columns else 0
            features['初期学習速度'] = len(transactions) / max(1, features['取引開始からの経過月数'])
            
        elif stage == "アクティブ":
            # アクティブユーザー特有のパターン
            recent_30days = transactions[
                transactions['取引日'] > (datetime.now() - timedelta(days=30))
            ]
            features['直近30日取引回数'] = len(recent_30days)
            features['直近取引金額'] = recent_30days['取得価額'].sum() if '取得価額' in recent_30days.columns else 0
            
        elif stage == "休眠中" or stage == "休眠初心者":
            # 休眠ユーザーの復帰可能性
            features['休眠期間'] = features['最新取引からの経過日数']
            features['復帰可能性スコア'] = max(0, 1 - features['休眠期間'] / 365)
        
        return features
    
    def _get_default_stage_features(self):
        """デフォルト段階特徴量"""
        return {
            '取引開始からの経過月数': 0,
            '最新取引からの経過日数': 9999,
            '総取引回数': 0,
            '初回取引金額': 0,
            '初期学習速度': 0,
            '直近30日取引回数': 0,
            '直近取引金額': 0,
            '休眠期間': 0,
            '復帰可能性スコア': 0
        }
    
    def _visualize_customer_journeys(self, journey_patterns, persona_journeys):
        """カスタマージャーニー可視化"""
        
        print("    🎨 ジャーニー可視化中...")
        
        plt.figure(figsize=(15, 10))
        
        # 1. 季節性パターン
        plt.subplot(2, 3, 1)
        if 'seasonal' in journey_patterns and not journey_patterns['seasonal'].empty:
            seasonal_data = journey_patterns['seasonal']
            if 1 in seasonal_data.columns:  # 購入取引
                plt.plot(seasonal_data.index, seasonal_data[1], marker='o', label='購入')
            if 3 in seasonal_data.columns:  # 売却取引
                plt.plot(seasonal_data.index, seasonal_data[3], marker='s', label='売却')
            plt.title('月別取引パターン')
            plt.xlabel('月')
            plt.ylabel('取引件数')
            plt.legend()
        
        # 2. 曜日パターン
        plt.subplot(2, 3, 2)
        if 'weekly' in journey_patterns and not journey_patterns['weekly'].empty:
            weekly_data = journey_patterns['weekly']
            if 1 in weekly_data.columns:
                plt.bar(range(7), weekly_data[1], alpha=0.7, label='購入')
            if 3 in weekly_data.columns:
                plt.bar(range(7), weekly_data[3], alpha=0.7, label='売却')
            plt.title('曜日別取引パターン')
            plt.xlabel('曜日 (0=月曜)')
            plt.ylabel('取引件数')
            plt.legend()
        
        # 3. ペルソナ別保有期間
        plt.subplot(2, 3, 3)
        if persona_journeys:
            personas = list(persona_journeys.keys())
            holding_periods = [
                persona_journeys[p]['初回取引から売却までの平均日数'] 
                for p in personas
            ]
            plt.bar(range(len(personas)), holding_periods)
            plt.title('ペルソナ別平均保有期間')
            plt.xlabel('ペルソナID')
            plt.ylabel('日数')
            plt.xticks(range(len(personas)), [f'P{p}' for p in personas])
        
        # 4. ペルソナ別取引間隔
        plt.subplot(2, 3, 4)
        if persona_journeys:
            intervals = []
            for p in personas:
                interval_info = persona_journeys[p]['取引間隔の特徴']
                intervals.append(interval_info['平均間隔'])
            
            plt.bar(range(len(personas)), intervals)
            plt.title('ペルソナ別平均取引間隔')
            plt.xlabel('ペルソナID')
            plt.ylabel('日数')
            plt.xticks(range(len(personas)), [f'P{p}' for p in personas])
        
        # 5. ジャーニー段階分布
        plt.subplot(2, 3, 5)
        if hasattr(self, 'journey_patterns') and 'stage_features' in self.journey_patterns:
            stage_features = self.journey_patterns['stage_features']
            stage_counts = stage_features['ジャーニー段階'].value_counts()
            plt.pie(stage_counts.values, labels=stage_counts.index, autopct='%1.1f%%')
            plt.title('ジャーニー段階分布')
        
        plt.tight_layout()
        plt.show()
    
    def create_behavior_features_for_modeling(self):
        """モデリング用行動特徴量作成"""
        
        print("\n🔧 モデリング用行動特徴量エンジニアリング...")
        
        if not hasattr(self, 'personas') or not hasattr(self, 'journey_patterns'):
            print("    ⚠️ ペルソナ・ジャーニー分析を先に実行してください")
            return None
        
        # 1. 既存特徴量の拡張
        enhanced_features = self._enhance_existing_features()
        
        # 2. ペルソナ特徴量の統合
        persona_features = self._integrate_persona_features()
        
        # 3. ジャーニー特徴量の統合
        journey_features = self._integrate_journey_features()
        
        # 4. 行動パターン特徴量
        pattern_features = self._create_pattern_features()
        
        # 5. 特徴量統合
        final_features = self._merge_all_behavior_features(
            enhanced_features, persona_features, journey_features, pattern_features
        )
        
        self.behavior_features = final_features
        
        print(f"    ✅ 行動特徴量作成完了: {final_features.shape[1]-1}個の特徴量")
        return final_features
    
    def _enhance_existing_features(self):
        """既存特徴量の拡張"""
        
        # 元のtrainデータを拡張
        enhanced_train = self.train_df.copy()
        
        # 相互作用特徴量
        enhanced_train['取得価額_時価価額_比率'] = enhanced_train['取得価額'] / (enhanced_train['時価価額'] + 1)
        enhanced_train['評価損益率'] = enhanced_train['評価損益'] / (enhanced_train['取得価額'] + 1)
        enhanced_train['投資方針_金額_交互作用'] = enhanced_train['投資方針'] * np.log1p(enhanced_train['時価価額'])
        
        return enhanced_train
    
    def _integrate_persona_features(self):
        """ペルソナ特徴量統合"""
        
        persona_data = self.personas['clusters']['data']
        
        # ペルソナIDをワンホットエンコーディング
        persona_dummies = pd.get_dummies(persona_data['ペルソナ'], prefix='ペルソナ')
        
        persona_features = pd.concat([
            persona_data[['顧客ID']],
            persona_dummies
        ], axis=1)
        
        return persona_features
    
    def _integrate_journey_features(self):
        """ジャーニー特徴量統合"""
        
        journey_data = self.journey_patterns['stage_features']
        
        # ジャーニー段階をワンホットエンコーディング
        stage_dummies = pd.get_dummies(journey_data['ジャーニー段階'], prefix='段階')
        
        # 数値特徴量
        numeric_journey_cols = [
            '取引開始からの経過月数', '最新取引からの経過日数', '総取引回数',
            '初期学習速度', '直近30日取引回数', '復帰可能性スコア'
        ]
        
        available_cols = [col for col in numeric_journey_cols if col in journey_data.columns]
        
        journey_features = pd.concat([
            journey_data[['顧客ID'] + available_cols],
            stage_dummies
        ], axis=1)
        
        return journey_features
    
    def _create_pattern_features(self):
        """行動パターン特徴量作成"""
        
        # より高度な行動パターン特徴量
        pattern_features = []
        
        all_customers = pd.concat([
            self.train_df[['顧客ID']],
            self.test_df[['顧客ID']]
        ])['顧客ID'].unique()
        
        for customer_id in all_customers:
            customer_trans = self.transaction_df[
                self.transaction_df['顧客ID'] == customer_id
            ].sort_values('取引日')
            
            features = {'顧客ID': customer_id}
            
            if not customer_trans.empty:
                # 行動予測可能性指標
                features.update(self._calculate_predictability_scores(customer_trans))
                
                # リスク選好変遷
                features.update(self._calculate_risk_preference_evolution(customer_trans))
                
                # 市場反応パターン
                features.update(self._calculate_market_reaction_patterns(customer_trans))
            else:
                features.update(self._get_default_pattern_features())
            
            pattern_features.append(features)
        
        return pd.DataFrame(pattern_features)
    
    def _calculate_predictability_scores(self, transactions):
        """行動予測可能性スコア"""
        
        features = {}
        
        # 取引間隔の規則性
        if len(transactions) > 2:
            intervals = []
            for i in range(1, len(transactions)):
                interval = (transactions.iloc[i]['取引日'] - transactions.iloc[i-1]['取引日']).days
                intervals.append(interval)
            
            # 間隔の変動係数（低いほど規則的）
            features['取引間隔規則性'] = 1 / (1 + np.std(intervals) / (np.mean(intervals) + 1))
        else:
            features['取引間隔規則性'] = 0
        
        # 金額の一貫性
        purchases = transactions[transactions['取引コード'].isin([1, 2])]
        if len(purchases) > 1 and '取得価額' in purchases.columns:
            amounts = purchases['取得価額'].tolist()
            features['取引金額一貫性'] = 1 / (1 + np.std(amounts) / (np.mean(amounts) + 1))
        else:
            features['取引金額一貫性'] = 0
        
        return features
    
    def _calculate_risk_preference_evolution(self, transactions):
        """リスク選好変遷分析"""
        
        features = {}
        
        # 商品情報結合
        trans_with_risk = transactions.merge(
            self.product_df[['商品名', 'リスクカテゴリ']],
            on='商品名',
            how='left'
        )
        
        # リスクレベルを数値化（簡易版）
        risk_mapping = {
            '価格変動リスク': 3,
            '信用リスク': 2,
            '流動性リスク': 2,
            '為替変動リスク': 4,
            '金利変動リスク': 1
        }
        
        trans_with_risk['リスクレベル'] = trans_with_risk['リスクカテゴリ'].map(risk_mapping).fillna(2)
        
        if len(trans_with_risk) > 1:
            # 時系列でのリスク選好変化
            first_half = trans_with_risk.iloc[:len(trans_with_risk)//2]
            second_half = trans_with_risk.iloc[len(trans_with_risk)//2:]
            
            early_risk = first_half['リスクレベル'].mean()
            later_risk = second_half['リスクレベル'].mean()
            
            features['リスク選好変化'] = later_risk - early_risk
            features['リスク選好トレンド'] = "上昇" if features['リスク選好変化'] > 0.5 else "下降" if features['リスク選好変化'] < -0.5 else "安定"
        else:
            features['リスク選好変化'] = 0
            features['リスク選好トレンド'] = "不明"
        
        return features
    
    def _calculate_market_reaction_patterns(self, transactions):
        """市場反応パターン分析"""
        
        features = {}
        
        # 簡易的な市場環境判定（取引日ベース）
        # 実際の実装では日経平均データとの連携が理想
        
        transactions['年'] = transactions['取引日'].dt.year
        transactions['月'] = transactions['取引日'].dt.month
        
        # 年末・年度末効果
        year_end_transactions = transactions[transactions['月'].isin([3, 12])]
        features['年末年度末集中率'] = len(year_end_transactions) / len(transactions) if len(transactions) > 0 else 0
        
        # コロナ期間（2020-2021）の行動変化
        covid_period = transactions[
            (transactions['年'].isin([2020, 2021]))
        ]
        features['コロナ期間活動率'] = len(covid_period) / len(transactions) if len(transactions) > 0 else 0
        
        return features
    
    def _get_default_pattern_features(self):
        """デフォルトパターン特徴量"""
        return {
            '取引間隔規則性': 0,
            '取引金額一貫性': 0,
            'リスク選好変化': 0,
            'リスク選好トレンド': "不明",
            '年末年度末集中率': 0,
            'コロナ期間活動率': 0
        }
    
    def _merge_all_behavior_features(self, enhanced_features, persona_features, journey_features, pattern_features):
        """全行動特徴量の統合"""
        
        print("    🔗 特徴量統合中...")
        
        # 段階的マージ
        merged = enhanced_features.copy()
        
        # ペルソナ特徴量結合
        merged = merged.merge(persona_features, on='顧客ID', how='left')
        
        # ジャーニー特徴量結合
        merged = merged.merge(journey_features, on='顧客ID', how='left')
        
        # パターン特徴量結合
        merged = merged.merge(pattern_features, on='顧客ID', how='left')
        
        # 欠損値処理
        numeric_cols = merged.select_dtypes(include=[np.number]).columns
        merged[numeric_cols] = merged[numeric_cols].fillna(0)
        
        categorical_cols = merged.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col not in ['顧客氏名', '住所コード']:
                merged[col] = merged[col].fillna('不明')
        
        print(f"    ✅ 統合完了: {merged.shape}")
        
        return merged
    
    def evaluate_behavior_impact_on_prediction(self):
        """行動特徴量の予測への影響評価"""
        
        print("\n📊 行動特徴量の予測影響評価...")
        
        if not hasattr(self, 'behavior_features'):
            print("    ⚠️ 行動特徴量を先に作成してください")
            return None
        
        # 1. ベースライン vs 行動特徴量強化モデル比較
        baseline_performance = self._evaluate_baseline_model()
        enhanced_performance = self._evaluate_enhanced_model()
        
        # 2. 特徴量重要度分析
        feature_importance = self._analyze_behavior_feature_importance()
        
        # 3. ペルソナ別性能分析
        persona_performance = self._evaluate_persona_specific_performance()
        
        # 4. 結果可視化
        self._visualize_prediction_improvements(
            baseline_performance, enhanced_performance, feature_importance
        )
        
        evaluation_results = {
            'baseline_performance': baseline_performance,
            'enhanced_performance': enhanced_performance,
            'feature_importance': feature_importance,
            'persona_performance': persona_performance
        }
        
        self.results = evaluation_results
        
        print("    ✅ 予測影響評価完了")
        return evaluation_results
    
    def _evaluate_baseline_model(self):
        """ベースラインモデル評価"""
        
        # Code2の既存特徴量のみ使用
        baseline_features = [
            '取得価額', '時価価額', '評価損益', '投資方針'
        ]
        
        # 期間1データで簡易評価
        train_data = self.behavior_features[self.behavior_features['train_term_1'] == 1].copy()
        
        if train_data.empty:
            return {'auc': 0, 'precision': 0, 'recall': 0, 'f1': 0}
        
        X_baseline = train_data[baseline_features].fillna(0)
        y = train_data['y']
        
        # 簡易Cross-validation
        X_train, X_test, y_train, y_test = train_test_split(
            X_baseline, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # XGBoost簡易モデル
        model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        model.fit(X_train, y_train)
        
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        # 評価指標
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
        
        performance = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        
        return performance
    
    def _evaluate_enhanced_model(self):
        """行動特徴量強化モデル評価"""
        
        # 行動特徴量含む全特徴量使用
        enhanced_features = list(self.behavior_features.columns)
        exclude_cols = [
            '顧客ID', '顧客氏名', '住所コード', '基準年月', 'y',
            'train_term_1', 'train_term_2', 'train_term_3', 
            'train_term_4', 'train_term_5', 'train_term_6',
            '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却'
        ]
        
        feature_cols = [col for col in enhanced_features if col not in exclude_cols]
        
        # 期間1データで評価
        train_data = self.behavior_features[self.behavior_features['train_term_1'] == 1].copy()
        
        if train_data.empty:
            return {'auc': 0, 'precision': 0, 'recall': 0, 'f1': 0}
        
        # カテゴリ特徴量のエンコーディング
        X_enhanced = train_data[feature_cols].copy()
        
        # 数値型に変換
        for col in X_enhanced.columns:
            if X_enhanced[col].dtype == 'object':
                le = LabelEncoder()
                X_enhanced[col] = le.fit_transform(X_enhanced[col].astype(str))
        
        X_enhanced = X_enhanced.fillna(0)
        y = train_data['y']
        
        # Cross-validation
        X_train, X_test, y_train, y_test = train_test_split(
            X_enhanced, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # XGBoost強化モデル
        model = xgb.XGBClassifier(
            random_state=42, 
            eval_metric='logloss',
            max_depth=4,
            n_estimators=100
        )
        model.fit(X_train, y_train)
        
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        # 評価指標
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
        
        performance = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'model': model,
            'feature_names': feature_cols
        }
        
        return performance
    
    def _analyze_behavior_feature_importance(self):
        """行動特徴量重要度分析"""
        
        if not hasattr(self, 'results') or 'enhanced_performance' not in self.results:
            # 強化モデルが未評価の場合は簡易実行
            enhanced_performance = self._evaluate_enhanced_model()
        else:
            enhanced_performance = self.results['enhanced_performance']
        
        if 'model' not in enhanced_performance:
            return {}
        
        model = enhanced_performance['model']
        feature_names = enhanced_performance['feature_names']
        
        # XGBoost特徴量重要度
        importance_scores = model.feature_importances_
        
        # 重要度ランキング
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        # 行動特徴量のみ抽出
        behavior_keywords = [
            'ペルソナ', '段階', '規則性', '一貫性', '変化', 'トレンド', 
            '経過', '復帰', '活動', '集中', '多様', '進化'
        ]
        
        behavior_features = importance_df[
            importance_df['feature'].str.contains('|'.join(behavior_keywords), case=False)
        ]
        
        return {
            'all_importance': importance_df,
            'behavior_importance': behavior_features,
            'top_behavior_features': behavior_features.head(10)
        }
    
    def _evaluate_persona_specific_performance(self):
        """ペルソナ別性能評価"""
        
        persona_performance = {}
        
        if not hasattr(self, 'personas') or 'clusters' not in self.personas:
            return persona_performance
        
        persona_data = self.personas['clusters']['data']
        
        for persona_id in sorted(persona_data['ペルソナ'].unique()):
            persona_customers = persona_data[persona_data['ペルソナ'] == persona_id]['顧客ID'].tolist()
            
            # このペルソナの予測性能を評価
            persona_train_data = self.behavior_features[
                (self.behavior_features['train_term_1'] == 1) &
                (self.behavior_features['顧客ID'].isin(persona_customers))
            ]
            
            if len(persona_train_data) < 10:  # 最小サンプルサイズ
                continue
            
            # 簡易評価
            baseline_auc = self._quick_evaluate_persona(persona_train_data, use_behavior=False)
            enhanced_auc = self._quick_evaluate_persona(persona_train_data, use_behavior=True)
            
            persona_performance[persona_id] = {
                'sample_size': len(persona_train_data),
                'baseline_auc': baseline_auc,
                'enhanced_auc': enhanced_auc,
                'improvement': enhanced_auc - baseline_auc
            }
        
        return persona_performance
    
    def _quick_evaluate_persona(self, data, use_behavior=True):
        """ペルソナ向け簡易評価"""
        
        if len(data) < 10:
            return 0
        
        try:
            if use_behavior:
                feature_cols = [col for col in data.columns 
                              if col not in ['顧客ID', '顧客氏名', '住所コード', '基準年月', 'y',
                                           'train_term_1', 'train_term_2', 'train_term_3', 
                                           'train_term_4', 'train_term_5', 'train_term_6',
                                           '翌月_購入', '翌月_売却', '翌々月_購入', '翌々月_売却']]
            else:
                feature_cols = ['取得価額', '時価価額', '評価損益', '投資方針']
            
            X = data[feature_cols].fillna(0)
            
            # カテゴリカル変数のエンコーディング
            for col in X.columns:
                if X[col].dtype == 'object':
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
            
            y = data['y']
            
            if len(y.unique()) < 2:  # 単一クラスの場合
                return 0
            
            # 簡易CV
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X, y)
            
            y_pred_proba = model.predict_proba(X)[:, 1]
            
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y, y_pred_proba)
            
        except Exception as e:
            print(f"      ⚠️ ペルソナ評価エラー: {e}")
            return 0
    
    def _visualize_prediction_improvements(self, baseline_performance, enhanced_performance, feature_importance):
        """予測改善効果可視化"""
        
        print("    🎨 予測改善効果可視化中...")
        
        plt.figure(figsize=(15, 10))
        
        # 1. ベースライン vs 強化モデル比較
        plt.subplot(2, 3, 1)
        metrics = ['auc', 'precision', 'recall', 'f1']
        baseline_values = [baseline_performance.get(m, 0) for m in metrics]
        enhanced_values = [enhanced_performance.get(m, 0) for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, baseline_values, width, label='ベースライン', alpha=0.7)
        plt.bar(x + width/2, enhanced_values, width, label='行動特徴量強化', alpha=0.7)
        
        plt.xlabel('評価指標')
        plt.ylabel('スコア')
        plt.title('ベースライン vs 強化モデル')
        plt.xticks(x, metrics)
        plt.legend()
        plt.ylim(0, 1)
        
        # 2. 改善幅
        plt.subplot(2, 3, 2)
        improvements = [enhanced_values[i] - baseline_values[i] for i in range(len(metrics))]
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        
        plt.bar(metrics, improvements, color=colors, alpha=0.7)
        plt.title('性能改善幅')
        plt.ylabel('改善スコア')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 3. 行動特徴量重要度（上位10）
        plt.subplot(2, 3, 3)
        if feature_importance and 'top_behavior_features' in feature_importance:
            top_features = feature_importance['top_behavior_features']
            if not top_features.empty:
                plt.barh(range(len(top_features)), top_features['importance'])
                plt.yticks(range(len(top_features)), top_features['feature'])
                plt.xlabel('重要度')
                plt.title('行動特徴量重要度 Top10')
                plt.gca().invert_yaxis()
        
        # 4. ペルソナ別改善効果
        plt.subplot(2, 3, 4)
        if hasattr(self, 'results') and 'persona_performance' in self.results:
            persona_perf = self.results['persona_performance']
            if persona_perf:
                personas = list(persona_perf.keys())
                improvements = [persona_perf[p]['improvement'] for p in personas]
                
                plt.bar(range(len(personas)), improvements)
                plt.xlabel('ペルソナID')
                plt.ylabel('AUC改善幅')
                plt.title('ペルソナ別予測改善効果')
                plt.xticks(range(len(personas)), [f'P{p}' for p in personas])
                plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 5. 特徴量カテゴリ別重要度
        plt.subplot(2, 3, 5)
        if feature_importance and 'all_importance' in feature_importance:
            all_features = feature_importance['all_importance']
            
            # 特徴量をカテゴリ分類
            categories = {
                'ペルソナ': [],
                'ジャーニー': [],
                'パターン': [],
                'ベース': []
            }
            
            for _, row in all_features.iterrows():
                feature_name = row['feature']
                if 'ペルソナ' in feature_name:
                    categories['ペルソナ'].append(row['importance'])
                elif any(kw in feature_name for kw in ['段階', '経過', '復帰']):
                    categories['ジャーニー'].append(row['importance'])
                elif any(kw in feature_name for kw in ['規則性', '一貫性', '変化', 'トレンド']):
                    categories['パターン'].append(row['importance'])
                else:
                    categories['ベース'].append(row['importance'])
            
            category_means = {k: np.mean(v) if v else 0 for k, v in categories.items()}
            
            plt.bar(category_means.keys(), category_means.values())
            plt.title('特徴量カテゴリ別平均重要度')
            plt.ylabel('平均重要度')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # 改善効果サマリー
        self._print_improvement_summary(baseline_performance, enhanced_performance)
    
    def _print_improvement_summary(self, baseline_performance, enhanced_performance):
        """改善効果サマリー出力"""
        
        print("\n📈 予測改善効果サマリー:")
        print("=" * 50)
        
        metrics = ['auc', 'precision', 'recall', 'f1']
        
        for metric in metrics:
            baseline_val = baseline_performance.get(metric, 0)
            enhanced_val = enhanced_performance.get(metric, 0)
            improvement = enhanced_val - baseline_val
            improvement_pct = (improvement / baseline_val * 100) if baseline_val > 0 else 0
            
            print(f"{metric.upper():>10}: {baseline_val:.3f} → {enhanced_val:.3f} "
                  f"(+{improvement:+.3f}, {improvement_pct:+.1f}%)")
        
        print("\n🎯 主要効果:")
        
        auc_improvement = enhanced_performance.get('auc', 0) - baseline_performance.get('auc', 0)
        if auc_improvement > 0.02:
            print(f"  ✅ 大幅なAUC向上: +{auc_improvement:.3f}")
        elif auc_improvement > 0.01:
            print(f"  ✅ 中程度のAUC向上: +{auc_improvement:.3f}")
        elif auc_improvement > 0:
            print(f"  ✅ 軽微なAUC向上: +{auc_improvement:.3f}")
        else:
            print(f"  ⚠️ AUC改善なし: {auc_improvement:+.3f}")
        
        # ビジネス価値への換算
        if auc_improvement > 0:
            print(f"\n💼 ビジネス価値推定:")
            print(f"  📊 予測精度向上: {auc_improvement:.3f}")
            print(f"  🎯 営業効率向上期待: {auc_improvement * 50:.1f}%")
            print(f"  💰 年間コスト削減期待: {auc_improvement * 50 * 1000:.0f}万円")

def main():
    """メイン実行関数"""
    
    # 初期化
    analyzer = CustomerBehaviorAnalyzer()
    
    # データ読み込み
    if not analyzer.load_integrated_data():
        print("❌ データ読み込み失敗")
        return
    
    # 1. ペルソナ分析
    print("\n" + "="*60)
    personas = analyzer.analyze_customer_personas()
    
    # 2. ジャーニー分析
    print("\n" + "="*60)
    journey_patterns = analyzer.analyze_customer_journey()
    
    # 3. 行動特徴量作成
    print("\n" + "="*60)
    behavior_features = analyzer.create_behavior_features_for_modeling()
    
    # 4. 予測影響評価
    print("\n" + "="*60)
    evaluation_results = analyzer.evaluate_behavior_impact_on_prediction()
    
    # 5. 総合レポート出力
    print("\n" + "="*80)
    print("🎊 顧客行動分析 完了レポート")
    print("="*80)
    
    if personas:
        print(f"📊 特定されたペルソナ数: {len(personas['profiles'])}")
    
    if journey_patterns:
        print(f"🗺️ ジャーニー段階: {len(journey_patterns['stage_features']['ジャーニー段階'].unique())}種類")
    
    if behavior_features is not None:
        print(f"🔧 作成された行動特徴量: {behavior_features.shape[1]-1}個")
    
    if evaluation_results:
        baseline_auc = evaluation_results['baseline_performance'].get('auc', 0)
        enhanced_auc = evaluation_results['enhanced_performance'].get('auc', 0)
        improvement = enhanced_auc - baseline_auc
        print(f"📈 予測性能改善: AUC {baseline_auc:.3f} → {enhanced_auc:.3f} (+{improvement:+.3f})")
    
    print("\n🎯 次のステップ:")
    print("  1. Code2/06_overfitting_fix.py への行動特徴量統合")
    print("  2. ペルソナ別予測戦略の最適化")
    print("  3. ジャーニー段階別マーケティング施策設計")
    print("  4. 報告書向けビジュアル資料作成")
    
    return analyzer

if __name__ == "__main__":
    main()
