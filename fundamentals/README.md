# Fundamentals

Algoritmaların **kütüphane kullanmadan (NumPy ile)** uygulamaları. Amaç `fit()` çağırmak değil, her adımın matematiğini kodla göstermek. Mümkün olan her yerde sonuç `scikit-learn` / `PyTorch` karşılığıyla karşılaştırılır.

Her konu kendi klasöründe yer alır: `README.md` (matematik ve türetim), `.py` uygulaması ve karşılaştırma.

## Plan

- [ ] `linear_regression/`: kapalı form (normal denklemler) ve gradient descent; öğrenme oranının etkisi
- [ ] `logistic_regression/`: cross-entropy türevi, karar sınırı, L1/L2 regularization
- [ ] `bias_variance/`: polinom derecesi ile train/val hatası; k-fold cross-validation
- [ ] `kmeans/`: Lloyd algoritması, k-means++ başlatma, dirsek yöntemi
- [ ] `pca/`: kovaryans ve SVD ile PCA; multispektral bir görüntüde bant sıkıştırma
- [ ] `mlp_from_scratch/`: forward/backward pass, gradient check; aynı ağın PyTorch karşılığı
- [ ] `decision_tree/`: Gini/entropi, bölme seçimi; Random Forest'a geçiş
