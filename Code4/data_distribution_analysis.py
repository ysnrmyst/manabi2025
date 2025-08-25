# -*- coding: utf-8 -*-
"""
Code4 データ分布分析ツール
train.csvとtest.csvの分布を詳細に分析し、V02改善の指針を提供
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pytz
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =============================================================================
# Configクラスの定義（Google Colaboratory環境用）
# =============================================================================

class Config:
    """実験設定の集約クラス"""
    
    # ファイルパス
    TRAIN_PATH = '/content/drive/MyDrive/MDXQ/train.csv'
    TEST_PATH = '/content/drive/MyDrive/MDXQ/test.csv'
    NIKKEI_PATH = '/content/drive/MyDrive/MDXQ/Nikkei.csv'
    PRODUCT_LIST_PATH = '/content/drive/MyDrive/MDXQ/商品リスト.csv'
    SUITABILITY_PATH = '/content/drive/MyDrive/MDXQ/適合性判定シート一覧表.csv'
    TRANSACTION_PATH = '/content/drive/MyDrive/MDXQ/約定データ一覧表.csv'
    MONTHLY_HOLDINGS_DIR = '/content/drive/MyDrive/MDXQ/月次保有明細/'
    
    # 日本時間設定
    TIMEZONE = 'Asia/Tokyo'
    
    # 出力パス
    OUTPUT_PATH = '/content/drive/MyDrive/MDXQ/temp/'
    REPORT_PATH = '/content/drive/MyDrive/MDXQ/reports/'
    
    # 実験フォルダ設定
    EXPERIMENT_BASE_PATH = '/content/drive/MyDrive/MDXQ/experiments/'
    EXPERIMENT_NAME = None
    EXPERIMENT_PATH = None

# =============================================================================
# データ分布分析クラス
# =============================================================================

class DataDistributionAnalyzer:
    """データ分布分析クラス"""
    
    def __init__(self):
        """初期化"""
        self.train_df = None
        self.test_df = None
        self.processed_train_df = None
        self.processed_test_df = None
        self.analysis_results = {}
        self.output_dir = None
        
    def load_v01_data(self):
        """V01の結果データを読み込み"""
        print("📂 V01の結果データを読み込み中...")
        
        try:
            # Step 5の結果を読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '05_hybrid_integration_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 5の結果ファイルが見つかりません: {temp_path}")
                return False
            
            with open(temp_path, 'rb') as f:
                step5_data = pickle.load(f)
            
            # データの復元
            self.processed_train_df = step5_data['processed_train_df']
            self.processed_test_df = step5_data['processed_test_df']
            self.train_df = step5_data['original_train_df']
            self.test_df = step5_data['original_test_df']
            
            print(f"  ✅ V01データ読み込み完了")
            print(f"    - 処理済みtrain.csv: {self.processed_train_df.shape}")
            print(f"    - 処理済みtest.csv: {self.processed_test_df.shape}")
            print(f"    - 元train.csv: {self.train_df.shape}")
            print(f"    - 元test.csv: {self.test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ V01データ読み込みエラー: {e}")
            return False
    
    def prepare_analysis_data(self):
        """分析用データの準備"""
        print("\n🔧 分析用データの準備中...")
        
        try:
            # 特徴量カラムの抽出（除外カラムを除く）
            exclude_columns = ['y', 'train_term_1', 'train_term_2', 'train_term_3', 
                             'train_term_4', 'train_term_5', 'train_term_6',
                             'ID', '顧客ID']
            
            # train.csvの特徴量
            train_features = [col for col in self.processed_train_df.columns 
                            if col not in exclude_columns]
            
            # test.csvの特徴量
            test_features = [col for col in self.processed_test_df.columns 
                           if col not in exclude_columns]
            
            # 共通の特徴量を抽出
            common_features = list(set(train_features) & set(test_features))
            
            print(f"  📊 特徴量分析:")
            print(f"    - train.csv特徴量数: {len(train_features)}")
            print(f"    - test.csv特徴量数: {len(test_features)}")
            print(f"    - 共通特徴量数: {len(common_features)}")
            
            # 分析用データフレームの作成
            self.train_analysis = self.processed_train_df[common_features]
            self.test_analysis = self.processed_test_df[common_features]
            
            print(f"  ✅ 分析用データ準備完了")
            print(f"    - train分析データ: {self.train_analysis.shape}")
            print(f"    - test分析データ: {self.test_analysis.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 分析用データ準備エラー: {e}")
            return False
    
    def basic_statistics_comparison(self):
        """基本統計量の比較"""
        print("\n📊 基本統計量の比較分析中...")
        
        try:
            # 数値型特徴量のみ抽出
            numeric_features = self.train_analysis.select_dtypes(include=[np.number]).columns.tolist()
            
            print(f"  📋 数値型特徴量数: {len(numeric_features)}")
            
            # 基本統計量の計算
            train_stats = self.train_analysis[numeric_features].describe()
            test_stats = self.test_analysis[numeric_features].describe()
            
            # 統計量の差分計算
            diff_stats = test_stats - train_stats
            diff_ratio = (test_stats / train_stats) - 1  # 相対差分
            
            # 結果を保存
            self.analysis_results['basic_stats'] = {
                'train_stats': train_stats,
                'test_stats': test_stats,
                'diff_stats': diff_stats,
                'diff_ratio': diff_ratio,
                'numeric_features': numeric_features
            }
            
            # 大きな差分がある特徴量を特定
            large_diff_features = []
            for feature in numeric_features:
                mean_diff_ratio = abs(diff_ratio.loc['mean', feature])
                if mean_diff_ratio > 0.5:  # 50%以上の差分
                    large_diff_features.append({
                        'feature': feature,
                        'train_mean': train_stats.loc['mean', feature],
                        'test_mean': test_stats.loc['mean', feature],
                        'diff_ratio': mean_diff_ratio
                    })
            
            # 差分の大きい順にソート
            large_diff_features.sort(key=lambda x: x['diff_ratio'], reverse=True)
            
            print(f"  📊 大きな分布差がある特徴量（上位10個）:")
            for i, feature_info in enumerate(large_diff_features[:10]):
                print(f"    {i+1}. {feature_info['feature']}")
                print(f"       - train平均: {feature_info['train_mean']:.4f}")
                print(f"       - test平均: {feature_info['test_mean']:.4f}")
                print(f"       - 差分率: {feature_info['diff_ratio']:.2%}")
            
            self.analysis_results['large_diff_features'] = large_diff_features
            
            return True
            
        except Exception as e:
            print(f"  ❌ 基本統計量比較エラー: {e}")
            return False
    
    def distribution_shape_analysis(self):
        """分布形状の分析"""
        print("\n📈 分布形状の分析中...")
        
        try:
            numeric_features = self.analysis_results['basic_stats']['numeric_features']
            
            # 歪度と尖度の計算
            train_skew = self.train_analysis[numeric_features].skew()
            test_skew = self.test_analysis[numeric_features].skew()
            train_kurt = self.train_analysis[numeric_features].kurtosis()
            test_kurt = self.test_analysis[numeric_features].kurtosis()
            
            # 分布形状の差分
            skew_diff = abs(test_skew - train_skew)
            kurt_diff = abs(test_kurt - train_kurt)
            
            # 分布形状が大きく異なる特徴量を特定
            shape_diff_features = []
            for feature in numeric_features:
                skew_diff_val = skew_diff[feature]
                kurt_diff_val = kurt_diff[feature]
                
                if skew_diff_val > 1.0 or kurt_diff_val > 2.0:  # 閾値
                    shape_diff_features.append({
                        'feature': feature,
                        'train_skew': train_skew[feature],
                        'test_skew': test_skew[feature],
                        'skew_diff': skew_diff_val,
                        'train_kurt': train_kurt[feature],
                        'test_kurt': test_kurt[feature],
                        'kurt_diff': kurt_diff_val
                    })
            
            # 差分の大きい順にソート
            shape_diff_features.sort(key=lambda x: max(x['skew_diff'], x['kurt_diff']), reverse=True)
            
            print(f"  📊 分布形状が大きく異なる特徴量（上位10個）:")
            for i, feature_info in enumerate(shape_diff_features[:10]):
                print(f"    {i+1}. {feature_info['feature']}")
                print(f"       - 歪度差分: {feature_info['skew_diff']:.3f}")
                print(f"       - 尖度差分: {feature_info['kurt_diff']:.3f}")
            
            self.analysis_results['shape_diff_features'] = shape_diff_features
            
            return True
            
        except Exception as e:
            print(f"  ❌ 分布形状分析エラー: {e}")
            return False
    
    def outlier_analysis(self):
        """外れ値分析"""
        print("\n🔍 外れ値分析中...")
        
        try:
            numeric_features = self.analysis_results['basic_stats']['numeric_features']
            
            outlier_features = []
            
            for feature in numeric_features:
                # IQR法による外れ値検出
                Q1_train = self.train_analysis[feature].quantile(0.25)
                Q3_train = self.train_analysis[feature].quantile(0.75)
                IQR_train = Q3_train - Q1_train
                
                Q1_test = self.test_analysis[feature].quantile(0.25)
                Q3_test = self.test_analysis[feature].quantile(0.75)
                IQR_test = Q3_test - Q1_test
                
                # 外れ値の割合
                train_outliers = ((self.train_analysis[feature] < (Q1_train - 1.5 * IQR_train)) | 
                                (self.train_analysis[feature] > (Q3_train + 1.5 * IQR_train))).sum()
                test_outliers = ((self.test_analysis[feature] < (Q1_test - 1.5 * IQR_test)) | 
                               (self.test_analysis[feature] > (Q3_test + 1.5 * IQR_test))).sum()
                
                train_outlier_ratio = train_outliers / len(self.train_analysis)
                test_outlier_ratio = test_outliers / len(self.test_analysis)
                
                # 外れ値割合が大きく異なる特徴量を特定
                outlier_ratio_diff = abs(test_outlier_ratio - train_outlier_ratio)
                
                if outlier_ratio_diff > 0.1:  # 10%以上の差分
                    outlier_features.append({
                        'feature': feature,
                        'train_outlier_ratio': train_outlier_ratio,
                        'test_outlier_ratio': test_outlier_ratio,
                        'outlier_ratio_diff': outlier_ratio_diff
                    })
            
            # 差分の大きい順にソート
            outlier_features.sort(key=lambda x: x['outlier_ratio_diff'], reverse=True)
            
            print(f"  📊 外れ値割合が大きく異なる特徴量（上位10個）:")
            for i, feature_info in enumerate(outlier_features[:10]):
                print(f"    {i+1}. {feature_info['feature']}")
                print(f"       - train外れ値割合: {feature_info['train_outlier_ratio']:.2%}")
                print(f"       - test外れ値割合: {feature_info['test_outlier_ratio']:.2%}")
                print(f"       - 差分: {feature_info['outlier_ratio_diff']:.2%}")
            
            self.analysis_results['outlier_features'] = outlier_features
            
            return True
            
        except Exception as e:
            print(f"  ❌ 外れ値分析エラー: {e}")
            return False
    
    def correlation_analysis(self):
        """相関分析"""
        print("\n🔗 相関分析中...")
        
        try:
            numeric_features = self.analysis_results['basic_stats']['numeric_features']
            
            # 相関行列の計算
            train_corr = self.train_analysis[numeric_features].corr()
            test_corr = self.test_analysis[numeric_features].corr()
            
            # 相関の差分
            corr_diff = abs(test_corr - train_corr)
            
            # 大きな相関変化がある特徴量ペアを特定
            large_corr_changes = []
            
            for i in range(len(numeric_features)):
                for j in range(i+1, len(numeric_features)):
                    feature1 = numeric_features[i]
                    feature2 = numeric_features[j]
                    
                    corr_diff_val = corr_diff.loc[feature1, feature2]
                    
                    if corr_diff_val > 0.3:  # 30%以上の相関変化
                        large_corr_changes.append({
                            'feature1': feature1,
                            'feature2': feature2,
                            'train_corr': train_corr.loc[feature1, feature2],
                            'test_corr': test_corr.loc[feature1, feature2],
                            'corr_diff': corr_diff_val
                        })
            
            # 差分の大きい順にソート
            large_corr_changes.sort(key=lambda x: x['corr_diff'], reverse=True)
            
            print(f"  📊 大きな相関変化がある特徴量ペア（上位10個）:")
            for i, pair_info in enumerate(large_corr_changes[:10]):
                print(f"    {i+1}. {pair_info['feature1']} vs {pair_info['feature2']}")
                print(f"       - train相関: {pair_info['train_corr']:.3f}")
                print(f"       - test相関: {pair_info['test_corr']:.3f}")
                print(f"       - 相関変化: {pair_info['corr_diff']:.3f}")
            
            self.analysis_results['large_corr_changes'] = large_corr_changes
            
            return True
            
        except Exception as e:
            print(f"  ❌ 相関分析エラー: {e}")
            return False
    
    def generate_recommendations(self):
        """V02改善の推奨事項を生成"""
        print("\n💡 V02改善推奨事項の生成中...")
        
        try:
            recommendations = {
                'scaling_needed': [],
                'outlier_handling': [],
                'feature_importance': [],
                'threshold_adjustment': []
            }
            
            # スケーリングが必要な特徴量
            large_diff_features = self.analysis_results.get('large_diff_features', [])
            for feature_info in large_diff_features[:20]:  # 上位20個
                recommendations['scaling_needed'].append({
                    'feature': feature_info['feature'],
                    'reason': f"分布差が大きい（差分率: {feature_info['diff_ratio']:.2%}）",
                    'priority': 'high' if feature_info['diff_ratio'] > 1.0 else 'medium'
                })
            
            # 外れ値処理が必要な特徴量
            outlier_features = self.analysis_results.get('outlier_features', [])
            for feature_info in outlier_features[:10]:  # 上位10個
                recommendations['outlier_handling'].append({
                    'feature': feature_info['feature'],
                    'reason': f"外れ値割合の差分が大きい（{feature_info['outlier_ratio_diff']:.2%}）",
                    'priority': 'high' if feature_info['outlier_ratio_diff'] > 0.2 else 'medium'
                })
            
            # 特徴量重要度の分析
            # std特徴量の特定
            std_features = [f for f in self.analysis_results['basic_stats']['numeric_features'] 
                          if '_std' in f]
            
            for std_feature in std_features:
                # 分布差を確認
                std_diff = next((f for f in large_diff_features if f['feature'] == std_feature), None)
                if std_diff:
                    recommendations['feature_importance'].append({
                        'feature': std_feature,
                        'action': '復活推奨',
                        'reason': f"std特徴量で分布差が大きい（差分率: {std_diff['diff_ratio']:.2%}）",
                        'priority': 'high'
                    })
            
            # 閾値調整の推奨
            recommendations['threshold_adjustment'].append({
                'current_threshold': 0.8,
                'recommended_threshold': 0.5,
                'reason': "分布差により、より低い閾値が適切",
                'priority': 'high'
            })
            
            self.analysis_results['recommendations'] = recommendations
            
            # 推奨事項の表示
            print(f"  📋 V02改善推奨事項:")
            
            print(f"    🔧 スケーリングが必要な特徴量（{len(recommendations['scaling_needed'])}個）:")
            for i, rec in enumerate(recommendations['scaling_needed'][:5]):
                print(f"      {i+1}. {rec['feature']} ({rec['priority']})")
            
            print(f"    🎯 外れ値処理が必要な特徴量（{len(recommendations['outlier_handling'])}個）:")
            for i, rec in enumerate(recommendations['outlier_handling'][:5]):
                print(f"      {i+1}. {rec['feature']} ({rec['priority']})")
            
            print(f"    ⭐ 復活推奨のstd特徴量（{len(recommendations['feature_importance'])}個）:")
            for i, rec in enumerate(recommendations['feature_importance']):
                print(f"      {i+1}. {rec['feature']} ({rec['priority']})")
            
            print(f"    🎚️ 閾値調整:")
            for rec in recommendations['threshold_adjustment']:
                print(f"      - 現在: {rec['current_threshold']} → 推奨: {rec['recommended_threshold']}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 推奨事項生成エラー: {e}")
            return False
    
    def save_analysis_results(self):
        """分析結果の保存"""
        print("\n💾 分析結果の保存中...")
        
        try:
            # 出力ディレクトリの作成
            timestamp = datetime.now(pytz.timezone(Config.TIMEZONE)).strftime("%Y%m%d_%H%M%S")
            self.output_dir = f"./Code4/Result/V02_analysis_{timestamp}"
            os.makedirs(self.output_dir, exist_ok=True)
            
            # 分析結果の保存
            analysis_path = os.path.join(self.output_dir, 'distribution_analysis_results.pkl')
            with open(analysis_path, 'wb') as f:
                pickle.dump(self.analysis_results, f)
            
            # レポートの生成
            report_path = os.path.join(self.output_dir, 'distribution_analysis_report.txt')
            self.generate_analysis_report(report_path)
            
            print(f"  ✅ 分析結果保存完了")
            print(f"    - 分析結果: {analysis_path}")
            print(f"    - レポート: {report_path}")
            print(f"    - 出力ディレクトリ: {self.output_dir}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ 分析結果保存エラー: {e}")
            return False
    
    def generate_analysis_report(self, report_path):
        """分析レポートの生成"""
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# Code4 データ分布分析レポート\n")
                f.write(f"# 生成日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}\n\n")
                
                f.write("## 📊 分析概要\n")
                f.write(f"- train.csv: {self.train_analysis.shape}\n")
                f.write(f"- test.csv: {self.test_analysis.shape}\n")
                f.write(f"- 共通特徴量数: {len(self.analysis_results['basic_stats']['numeric_features'])}\n\n")
                
                f.write("## 🔍 主要な発見\n\n")
                
                # 大きな分布差がある特徴量
                large_diff_features = self.analysis_results.get('large_diff_features', [])
                f.write("### 大きな分布差がある特徴量（上位10個）\n")
                for i, feature_info in enumerate(large_diff_features[:10]):
                    f.write(f"{i+1}. {feature_info['feature']}\n")
                    f.write(f"   - train平均: {feature_info['train_mean']:.4f}\n")
                    f.write(f"   - test平均: {feature_info['test_mean']:.4f}\n")
                    f.write(f"   - 差分率: {feature_info['diff_ratio']:.2%}\n\n")
                
                # 外れ値分析
                outlier_features = self.analysis_results.get('outlier_features', [])
                f.write("### 外れ値割合が大きく異なる特徴量（上位10個）\n")
                for i, feature_info in enumerate(outlier_features[:10]):
                    f.write(f"{i+1}. {feature_info['feature']}\n")
                    f.write(f"   - train外れ値割合: {feature_info['train_outlier_ratio']:.2%}\n")
                    f.write(f"   - test外れ値割合: {feature_info['test_outlier_ratio']:.2%}\n")
                    f.write(f"   - 差分: {feature_info['outlier_ratio_diff']:.2%}\n\n")
                
                # 推奨事項
                recommendations = self.analysis_results.get('recommendations', {})
                f.write("## 💡 V02改善推奨事項\n\n")
                
                f.write("### スケーリングが必要な特徴量\n")
                for rec in recommendations.get('scaling_needed', [])[:10]:
                    f.write(f"- {rec['feature']} ({rec['priority']}): {rec['reason']}\n")
                f.write("\n")
                
                f.write("### 復活推奨のstd特徴量\n")
                for rec in recommendations.get('feature_importance', []):
                    f.write(f"- {rec['feature']} ({rec['priority']}): {rec['reason']}\n")
                f.write("\n")
                
                f.write("### 閾値調整\n")
                for rec in recommendations.get('threshold_adjustment', []):
                    f.write(f"- 現在: {rec['current_threshold']} → 推奨: {rec['recommended_threshold']}\n")
                    f.write(f"  - 理由: {rec['reason']}\n")
                f.write("\n")
                
                f.write("## 🎯 次のステップ\n")
                f.write("1. std特徴量の復活\n")
                f.write("2. 特徴量スケーリングの実装\n")
                f.write("3. 動的閾値調整の実装\n")
                f.write("4. Step 6修正版の作成\n")
            
            return True
            
        except Exception as e:
            print(f"  ❌ レポート生成エラー: {e}")
            return False

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 データ分布分析ツール")
    print("=" * 80)
    
    # 分析クラスの初期化
    analyzer = DataDistributionAnalyzer()
    
    # 1. V01データの読み込み
    if not analyzer.load_v01_data():
        return False
    
    # 2. 分析用データの準備
    if not analyzer.prepare_analysis_data():
        return False
    
    # 3. 基本統計量の比較
    if not analyzer.basic_statistics_comparison():
        return False
    
    # 4. 分布形状の分析
    if not analyzer.distribution_shape_analysis():
        return False
    
    # 5. 外れ値分析
    if not analyzer.outlier_analysis():
        return False
    
    # 6. 相関分析
    if not analyzer.correlation_analysis():
        return False
    
    # 7. V02改善推奨事項の生成
    if not analyzer.generate_recommendations():
        return False
    
    # 8. 分析結果の保存
    if not analyzer.save_analysis_results():
        return False
    
    # 9. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ データ分布分析完了！")
    print("=" * 80)
    print("📊 分析結果:")
    print(f"  🔍 分布差分析: 完了")
    print(f"  📈 統計量比較: 完了")
    print(f"  🔍 外れ値分析: 完了")
    print(f"  🔗 相関分析: 完了")
    print(f"  💡 推奨事項: 生成完了")
    print(f"  📁 出力先: {analyzer.output_dir}")
    print("\n🎯 次のステップ:")
    print("  V02改善の実装（std特徴量復活、スケーリング、閾値調整）")
    
    return True

if __name__ == "__main__":
    main()
