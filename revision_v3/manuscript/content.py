# -*- coding: utf-8 -*-
"""Content of the revised manuscript (revision v3, source-grouped study)."""

TITLE = ("Center Loss does not buy robustness: a source-grouped, multi-seed study of "
         "fine-grained plant disease classification under image degradation")

AUTHORS = "Fengrui Dong"
AFFILIATION = "Shandong Agricultural University, Tai'an, Shandong, China"
CONTACT = "E-mail: 2787840694@qq.com; ORCID: 0009-0003-2466-3765"

ABSTRACT = (
    "Plant disease classifiers reach near-perfect accuracy on curated benchmarks but lose "
    "fine-grained discrimination when image detail degrades. A common remedy is to regularize "
    "the feature space, for example with Center Loss; a second is to augment training with "
    "degraded images. We compare the two under a protocol that removes two confounds of earlier "
    "evaluations. First, we audit the widely used Augmented PlantVillage split: 63.07% of its "
    "validation images share a source photograph with the training set, and in eight classes "
    "every validation source is present in training. We rebuild a source-grouped split (47,032 "
    "sources; 61,559 / 8,698 / 17,610 images) in which no source crosses a split. Second, we "
    "train eight seeds of a ResNet18 baseline, Center Loss, SE attention, AugMix and resolution "
    "augmentation, with two additional Center Loss weights over three seeds, and evaluate them "
    "on 18 degradation conditions with paired tests. On clean images the models are indistinguishable "
    "(99.63–99.71%). Center Loss gives no gain under resolution loss or blur and loses 6.43 "
    "percentage points under 50% occlusion (p = 0.008; worse in eight of eight seeds); SE "
    "attention is 6.79 points lower at 56×56 (uncorrected p = 0.023). Training-time data augmentation is "
    "what works: resolution augmentation adds 7.03, 35.75 and 65.54 points at 112×112, 56×56 "
    "and blur radius 4, and AugMix adds 4.06, 22.83 and 41.88. Neither helps under occlusion, "
    "and brightness is already handled well by the baseline. Robustness comes from augmentations "
    "that match the deployment degradation, not from feature compaction."
)

KEYWORDS = ("fine-grained recognition; degradation robustness; data augmentation; "
            "Center Loss; plant disease classification")

# block types: h1, h2, p, fig, table, caption, refs
BODY = [
    ("h1", "1 Introduction"),

    ("p", "Images that reach a field classifier are rarely the images on which it was trained. "
          "A camera on a sprayer, a drone or a phone records whatever light and focus conditions "
          "the day provides, and the resulting pictures differ from the curated leaves of public "
          "benchmarks in resolution, sharpness and composition. On PlantVillage [3, 17] a "
          "ResNet18 reaches 99.7% accuracy; the same network loses more than a third of its "
          "accuracy when the input is reduced to 56×56 pixels, and more than three quarters "
          "under a Gaussian blur of radius 4. Aggregate accuracy on the curated set therefore "
          "says little about deployed behaviour."),

    ("p", "The damage is not spread uniformly across classes. Many plant disease classes "
          "differ in lesion texture, and when texture disappears the classifier still knows it "
          "is looking at, say, a tomato, but no longer which disease it carries. The "
          "agronomically important failure is this within-species confusion, and it is what an "
          "aggregate accuracy hides. Section 4.6 quantifies it: at 112×112, 60.2% of the "
          "remaining errors stay inside the same crop species, whereas at 56×56 crop identity "
          "itself has largely gone and the share falls to 34.3%."),

    ("p", "Two families of remedy are in use. The first regularizes the feature space so that "
          "examples of one class remain close to a class centre. Center Loss [2] and margin "
          "losses such as ArcFace [26] were designed for face verification, and supervised "
          "contrastive learning [27] carries the same geometric idea into general representation "
          "learning; variants were later imported into plant disease recognition, often together "
          "with attention modules [12, 13]. The second family augments training with degraded images, either "
          "with generic mixtures of operations such as AugMix [24] or with the specific "
          "degradation expected at deployment, for instance random downscaling."),

    ("p", "The evidence for feature regularization in this setting is weaker than its "
          "popularity suggests. Evaluations commonly use the public train/validation split of "
          "an augmented benchmark, a small number of seeds, and no augmentation baseline, so it "
          "is difficult to tell whether a reported gain comes from the loss, from the evaluation "
          "split or from run-to-run variance. An earlier version of this study, using the "
          "public split and three seeds, reported that Center Loss raised degraded accuracy by "
          "7.77 percentage points. When the evaluation was rebuilt on an independent split with "
          "eight seeds, the gain disappeared. This paper reports the corrected comparison."),

    ("p", "The study makes three contributions. It quantifies source-level leakage in the "
          "commonly used Augmented PlantVillage split, where 63.07% of validation images share a "
          "source photograph with training, and provides a grouped replacement. It compares, "
          "under one protocol and eight seeds, a plain baseline, Center Loss at three weights "
          "(three seeds for the two additional weights), SE attention, AugMix and a matched "
          "resolution augmentation, on 18 degradation conditions with paired statistical tests. Finally, it locates the boundary of what "
          "each method can do: augmentation that matches the degradation restores accuracy "
          "almost completely, while no method tested addresses occlusion and brightness is "
          "largely unaffected."),

    ("h1", "2 Related work"),

    ("p", "Deep networks are the standard tool for image-based plant disease recognition, and "
          "the literature documents steady gains on curated datasets [4-6]. Reported systems add "
          "attention [8], squeeze-and-excitation blocks [14], optimized convolutional networks "
          "[7] or hierarchical transformers [9]. The benchmark itself is easy: PlantVillage "
          "images show isolated leaves against uniform backgrounds [3, 17], and accuracies above "
          "99% are routine. Field datasets such as PlantDoc [22], FieldPlant [23] and "
          "Tomato-Village [1] show how much of that accuracy depends on clean acquisition."),

    ("p", "Fine-grained recognition supplies the losses used in this literature. Bilinear "
          "pooling [10] and embedding objectives [11] were introduced to separate visually "
          "similar classes. Center Loss [2] learns a centre per class and penalizes the distance "
          "of each feature to its centre, which compacts classes in the embedding space. ArcFace "
          "[26] and supervised contrastive learning [27] extend the same geometric idea with "
          "angular margins or positive pairs. Attention modules, including SE blocks [12] and "
          "CBAM [13], take a different route and reweight channels or spatial locations."),

    ("p", "Robustness to corrupted inputs has its own literature. Hendrycks and Dietterich [15] "
          "established a corruption benchmark; Geirhos et al. [16, 28] showed that ImageNet "
          "classifiers rely on texture and on shortcuts that do not survive distribution shift. "
          "AugMix [24] mixes stochastic augmentations and enforces consistency to improve "
          "corruption robustness, and BlurPool [25] restores shift invariance by low-pass "
          "filtering before downsampling. These methods act on the data or on the operator, not "
          "on the geometry of the embedding."),

    ("p", "What is missing is a controlled comparison of the two families on an independent "
          "split. The present study fixes the backbone, optimizer, schedule and evaluation "
          "battery, varies only the training objective or augmentation, and reports paired "
          "tests rather than single runs."),

    ("h1", "3 Materials and methods"),

    ("h2", "3.1 Dataset and leakage audit"),
    ("p", "We use the New Plant Diseases Dataset, an offline-augmented derivative of "
          "PlantVillage that is widely used as a stronger benchmark [3, 17]. It contains 87,867 "
          "images in 38 classes, split by its authors into 70,295 training and 17,572 validation "
          "images. Offline augmentation means that each source photograph was rotated, flipped "
          "or rescaled several times before the split was drawn, so augmented copies of one "
          "leaf can fall on both sides."),

    ("p", "The file names retain the source identity: every file is named "
          "<source-uuid>___<original name>[_<augmentation>].JPG, so the 47,032 source "
          "photographs can be recovered exactly. Grouping by this prefix shows that 11,083 of "
          "the 17,572 validation images (63.07%) have a source photograph that also appears in "
          "training, that 8,685 of the 14,752 validation sources occur on both sides, and that "
          "in eight classes, including apple scab, cedar apple rust, tomato mosaic virus and "
          "five healthy classes, every validation source is present in training. The published validation split is "
          "therefore not an independent test set, and any model selected on it is selected on "
          "seen sources."),

    ("h2", "3.2 Source-grouped split"),
    ("p", "We rebuild the split at the level of source photographs. All augmentations of one "
          "source are assigned to the same subset, and sources are divided within each class in "
          "a 70/10/20 ratio with a fixed seed (42). The result contains 61,559 training, 8,698 "
          "validation and 17,610 test images from 32,926, 4,702 and 9,404 sources respectively "
          "(Table 1). An assertion in the split script rejects any source that appears in two "
          "subsets; none does. Checkpoint selection uses the validation subset only, and the "
          "test subset is not used for any model or hyperparameter choice; every model is "
          "evaluated on it after training."),

    ("table", "t1"),

    ("h2", "3.3 Models"),
    ("p", "All models use a ResNet18 backbone [18] with ImageNet weights from timm [19] and a "
          "38-way classifier. The baseline is trained with cross-entropy. Center Loss [2] adds "
          "a term λ * L_C to the cross-entropy, where L_C is the mean squared distance of "
          "each feature to its class centre; centers are optimized with SGD at learning rate "
          "0.5, and λ takes the values 0.003, 0.01 and 0.001. The SE model inserts a "
          "squeeze-and-excitation block [12] after each of the four residual stages. AugMix "
          "[24] is applied on top of the shared augmentation pipeline with severity 3, three "
          "mixture components and all operations enabled. Resolution augmentation randomly "
          "downsamples an image to 56, 112 or 168 pixels and upsamples it back to 224 with "
          "probability 0.5."),

    ("h2", "3.4 Training protocol"),
    ("p", "Every model shares the optimizer and schedule: Adam [20] with learning rate 1e-4, "
          "batch size 32, 20 epochs, mixed precision, and the same base augmentation (resize to "
          "224, horizontal flip, rotation by 15 degrees, colour jitter). The eight seeds are 42, "
          "123, 2024, 7, 2025, 3407, 99 and 1234. The checkpoint with the best validation "
          "accuracy is kept and used for all test evaluations. Center Loss is evaluated at the "
          "weight used in the earlier version (0.003) in all eight seeds; the two additional "
          "weights are run with three "
          "seeds each (42, 123, 2024), which is enough to see whether a gain of the size "
          "previously claimed is present."),

    ("h2", "3.5 Degradation battery"),
    ("p", "Test images are degraded in four families: resolution (bilinear downsampling to 112, "
          "56, 28 or 14 pixels and upsampling to 224), Gaussian blur (radius 2, 4, 6 or 8), "
          "brightness change (factors 0.7, 0.5, 0.3, 1.5 and 1.8) and occlusion (a grey square "
          "covering 20, 30, 40 or 50 percent of the image side). Occlusion positions are drawn "
          "from a fixed per-image seed, so every model sees the same patch on the same image. "
          "The clean condition is the same test set without degradation, giving 18 conditions "
          "in total."),

    ("h2", "3.6 Metrics and statistics"),
    ("p", "The primary metric is top-1 accuracy on the test subset. Results are reported as the "
          "mean and standard deviation over seeds. For each method and condition we compare "
          "per-seed accuracies with a two-sided Wilcoxon signed-rank test against the baseline, "
          "and we compare the predictions of each pair of models on the same test images with "
          "an exact McNemar test. We also report the share of errors that remain within the same "
          "crop species, defined by the class prefix, and per-class recall at 112×112. We use "
          "recall rather than gradient-based localization maps [21], because a scalar recall "
          "can be compared across models and seeds. Because 18 conditions are tested, p-values "
          "are reported per condition; for the six key conditions we also report Holm-adjusted "
          "values, and the main conclusions rest on effects that are consistent in all seeds."),

    ("h1", "4 Results"),

    ("h2", "4.1 Clean accuracy"),
    ("p", "On undegraded test images the five model families are indistinguishable: baseline 99.69%, "
          "Center Loss 99.63%, SE 99.71%, AugMix 99.66% and resolution augmentation 99.66% "
          "(standard deviations at or below 0.06 points); Table 2 gives the full battery. Any difference between the methods "
          "therefore lies in how they respond to degradation, not in what they learn about clean "
          "data."),

    ("table", "t2"),

    ("h2", "4.2 Resolution loss"),
    ("p", "Accuracy falls steeply as resolution decreases (Fig. 1). At 112×112 the baseline "
          "reaches 92.62%, at 56×56 63.63%, at 28×28 18.79% and at 14×14 3.83%. Center Loss is "
          "not better at any resolution: the difference is −0.26 points at 112 (p = 0.55) and "
          "−0.43 at 56 (p = 0.64), with no consistent direction across seeds. "
          "The two additional weights do not change this; λ = 0.01 gives 91.79% at 112 and "
          "λ = 0.001 gives 92.92%, both within seed-to-seed spread."),

    ("p", "Augmentation behaves differently. AugMix raises accuracy by 4.06 points at 112 "
          "(96.68%), 22.83 at 56 (86.46%) and 32.09 at 28 (50.88%); the paired Wilcoxon test is "
          "significant at p = 0.008 and all eight seeds improve. Resolution augmentation is "
          "stronger still where its training range covers the test condition: 99.65% at 112 and "
          "99.38% at 56, gains of 7.03 and 35.75 points, again in eight of eight seeds. Below "
          "its training range the advantage narrows: 79.51% at 28 and 8.02% at 14, still well "
          "above the baseline but far from clean performance. SE attention does not help and is "
          "6.79 points below the baseline at 56 (uncorrected p = 0.023), with only one seed improving."),

    ("fig", "fig_resolution.png",
     "Fig. 1 Test accuracy against input resolution for the five models (mean and standard "
     "deviation over eight seeds). Resolution augmentation trains with random downscaling to "
     "56–168 px; Center Loss uses λ = 0.003."),

    ("h2", "4.3 Blur"),
    ("p", "Gaussian blur produces the same ordering (Fig. 2). The baseline falls to 69.69% at "
          "radius 2, 23.03% at radius 4 and 9.25% at radius 6. Center Loss is again no better, "
          "and at radius 4 it is 3.70 points lower (p = 0.11). Resolution augmentation, whose "
          "training operation is a low-pass filter followed by upsampling, transfers directly to "
          "blur: 99.42% at radius 2, 88.57% at radius 4 and 35.16% at radius 6, gains of 29.73, "
          "65.54 and 25.91 points. AugMix follows with 88.49%, 64.90% and 32.79%. Both "
          "augmentations still improve the baseline at radius 8, although absolute accuracy is "
          "low for every model."),

    ("fig", "fig_blur.png",
     "Fig. 2 Test accuracy against Gaussian blur radius (logarithmic vertical axis; mean and "
     "standard deviation over eight seeds)."),

    ("h2", "4.4 Brightness change"),
    ("p", "Brightness is a much milder degradation for this dataset (Fig. 3). At factor 0.5 and "
          "1.8 all models remain above 97%. Only at factor 0.3 does a difference appear: the "
          "baseline reaches 94.00%, Center Loss 92.12%, SE 90.61%, AugMix 93.01% and resolution "
          "augmentation 96.96%. Resolution augmentation is the only method with a significant "
          "gain there (+2.96 points, p = 0.008), and the effect is small relative to the "
          "resolution and blur results. None of the objectives was designed for photometric "
          "change, and the ranking should not be over-interpreted."),

    ("fig", "fig_brightness.png",
     "Fig. 3 Test accuracy against brightness factor (1.0 is the original image; mean and "
     "standard deviation over eight seeds)."),

    ("h2", "4.5 Occlusion"),
    ("p", "Occlusion separates the methods more sharply than brightness (Fig. 4). At a patch "
          "covering 50% of the side, the baseline reaches 93.14% and SE 93.26%; Center Loss "
          "falls to 86.71%, 6.43 points below the baseline, "
          "with all eight seeds worse (p = 0.008), and the effect grows with weight: −9.06 "
          "points at λ = 0.01. AugMix reaches 92.89%, no better than the baseline, and "
          "resolution augmentation 91.41%, slightly below it (McNemar significant in seven of "
          "eight seeds). Neither augmentation was trained on images with content removed from a "
          "localized region, and neither compensates for it."),

    ("fig", "fig_occlusion.png",
     "Fig. 4 Test accuracy against the occlusion ratio, the side of the grey patch relative to "
     "the image side (mean and standard deviation over eight seeds)."),

    ("h2", "4.6 Error composition"),
    ("p", "The character of the errors changes with degradation (Fig. 5). On clean images, "
          "78.6% of baseline errors stay within the same crop species. At 112×112 the share is "
          "60.2% and at 56×56 it is 34.3%: coarse crop identity survives longer than lesion "
          "texture, so the remaining errors move outward into cross-crop confusions as detail is "
          "removed. This is the same pattern that motivated fine-grained remedies, and it "
          "persists after the split is corrected. Models that reduce the error rate show the "
          "same composition shift at a higher accuracy level: resolution augmentation keeps "
          "74.0% of its much fewer errors inside the crop at 112 and 65.7% at 56, because the "
          "surviving errors are the genuinely fine ones."),

    ("fig", "fig_composition.png",
     "Fig. 5 Share of errors that remain within the same crop species, as a function of input "
     "resolution (mean over eight seeds)."),

    ("h2", "4.7 Per-class behaviour"),
    ("p", "The aggregate degradation hides classes that fail much earlier (Fig. 6). At 112×112 "
          "the baseline recall is 57.2% for tomato target spot and 63.3% for tomato bacterial "
          "spot, against 98.0% and 99.8% on clean images. Resolution augmentation recovers these "
          "classes to 97.8% and 99.7% respectively, and AugMix to 87.0% and 77.1%. Several of "
          "the failing classes have lesions that are small relative to the leaf, which is "
          "consistent with a loss of texture detail rather than of colour or shape."),

    ("fig", "fig_perclass.png",
     "Fig. 6 Per-class recall at 112×112 for the fifteen classes with the lowest baseline recall "
     "(mean over eight seeds)."),

    ("h2", "4.8 Summary of paired tests"),
    ("p", "Table 3 collects the paired differences and significance levels. For λ = 0.003, no "
          "condition shows a seed-level improvement from Center Loss (all two-sided p > 0.05), "
          "and occlusion shows a significant loss; the two additional weights give no consistent "
          "gain either. SE is numerically lower at 56×56 (uncorrected p = 0.023); AugMix is significantly "
          "better under resolution loss and blur and does not differ significantly under "
          "brightness or occlusion; resolution augmentation is significantly better under "
          "resolution loss, blur and mild brightness, and numerically lower under 50% "
          "occlusion. After a Holm correction across the six key conditions, the occlusion loss "
          "of Center Loss (adjusted p = 0.047) and all augmentation gains (adjusted p ≤ 0.047) "
          "remain significant, whereas the SE difference at 56×56 does not (adjusted p = 0.14). "
          "Effect sizes follow the same pattern: dz between 4.3 and 9.6 for "
          "resolution augmentation on resolution and blur, against |dz| of at most 1.3 for "
          "Center Loss."),

    ("table", "t3"),

    ("h1", "5 Discussion"),

    ("h2", "5.1 Why feature compaction does not preserve detail"),
    ("p", "Center Loss constrains where a feature lies, not what it contains. Pulling examples "
          "toward a class centre reduces within-class variance, and on clean data this is "
          "harmless because the network already separates the classes. When the input loses "
          "texture, the information needed to separate two diseases of the same crop is no "
          "longer present in the feature, and no amount of geometric regularity restores it. "
          "The occlusion result is consistent with this reading. Removing a localized region is "
          "likely to move a feature away from every class centre, and a compactness term can "
          "then pull it toward an incorrect centre; the measured accuracy drop fits that "
          "account, although the embedding geometry itself was not inspected. A regularizer "
          "derived from the geometry of clean features cannot encode which details must be "
          "preserved."),

    ("h2", "5.2 Why matched augmentation works, and where it stops"),
    ("p", "Resolution augmentation and Gaussian blur both remove high spatial frequencies. A "
          "network trained with random downsampling learns to classify from the low-frequency "
          "content that survives, which is why it transfers from one operator to the other and "
          "why it reaches clean-level accuracy at 112 pixels. Its near-perfect accuracy at 112 "
          "and 56 should be read in that light: the training and test operators belong to the "
          "same family, so the result measures the value of matched training, and the drop at 28 "
          "and 14 marks where the match ends. AugMix does not target a particular frequency band "
          "but exposes the network to a wider mixture of transformations, and it improves "
          "robustness broadly without matching resolution augmentation's result."),

    ("p", "The same argument explains the failures. Occlusion removes information from a "
          "localized region; the rest of the image is intact, and the model has no training "
          "signal that teaches it to ignore a patch. Brightness is a global intensity shift "
          "that leaves the spatial structure untouched and is already handled well by the "
          "baseline, so augmentation aimed at detail loss has little room to help. A method that "
          "addresses occlusion would need occlusion-aware training or a mechanism for "
          "selective attention; neither was tested here."),

    ("h2", "5.3 Implications for evaluation"),
    ("p", "The corrected protocol changes the conclusion of the earlier version, and the reason "
          "is instructive. With 63% of the validation set sharing sources with training, a "
          "model is evaluated partly on images it has effectively seen, which can inflate "
          "absolute accuracy and make small architectural effects difficult to separate from "
          "split noise. Three seeds are too few to distinguish a real effect of a few points from "
          "run-to-run variation. Both problems are common in this literature, and the grouped "
          "split and eight-seed protocol used here are a cheap remedy."),

    ("h2", "5.4 Limitations"),
    ("p", "The study uses one dataset and one backbone. The dataset is an offline-augmented "
          "derivative of PlantVillage, and although source grouping removes cross-split leakage, "
          "the images remain studio photographs rather than field acquisitions; PlantDoc [22] "
          "and FieldPlant [23] would test the conclusions more severely. Because all "
          "augmentations of a source stay together, the test set is source-disjoint from "
          "training but contains several correlated copies of each source; the effective number "
          "of independent test photographs is 9,404 rather than 17,610. Source identity is "
          "recovered from file names, which is exact for this dataset but would not transfer to "
          "datasets without such metadata. The degradations are "
          "synthetic and controlled, and the occlusion operator is a grey patch that does not "
          "separate leaf from background. Only one GPU was available, which limits the number of "
          "seeds for the two additional Center Loss weights. All models share a 20-epoch "
          "schedule for comparability; augmentation-based methods might benefit from a longer "
          "schedule. Two further comparisons were not "
          "run: BlurPool [25], which changes the operator rather than the training data, and a "
          "combination of Center Loss with augmentation. Finally, the mechanism proposed in "
          "Section 5.1 is an interpretation of the accuracy and recall patterns; the feature "
          "geometry itself was not measured."),

    ("h1", "6 Conclusion"),
    ("p", "On a source-grouped split, with eight seeds and paired tests, feature-space "
          "regularization does not improve the robustness of a plant disease classifier to image "
          "degradation. Center Loss, at three weights, leaves accuracy under resolution loss and "
          "blur unchanged and is significantly worse under occlusion; SE attention gives no "
          "improvement and is lower at 56×56. Augmentation that matches the degradation does "
          "work: resolution "
          "augmentation restores clean-level accuracy at 112 and 56 pixels and transfers to "
          "Gaussian blur, and AugMix gives smaller but consistent gains. Neither addresses "
          "occlusion, and brightness remains mild for every model. For deployment, the practical "
          "lesson is to characterize the degradation expected in the field and to train against "
          "it, rather than to rely on a regularizer that compacts clean features."),

    ("h1", "Statements and Declarations"),
    ("p", "Competing interests: The author declares no competing interests."),
    ("p", "Funding: The author received no specific funding for this work."),
    ("p", "Data Availability: The PlantVillage dataset is publicly available at "
          "https://www.kaggle.com/datasets/emmarex/plantdisease and "
          "https://github.com/spMohanty/PlantVillage-Dataset. The source-grouped split, training "
          "scripts and evaluation code used in this study will be released upon publication at "
          "https://github.com/DFR666/dfr-plant-disease; until then they are available from the "
          "corresponding author for review purposes."),
    ("p", "Author Contributions: Fengrui Dong conceived the study, designed and conducted all "
          "experiments, analysed the results, and wrote the manuscript."),
    ("p", "Ethics approval and consent to participate: Not applicable."),
    ("p", "Consent for publication: Not applicable."),
    ("p", "Acknowledgements: The author thanks the creators and maintainers of the PlantVillage "
          "dataset and the open-source community for the deep learning libraries (PyTorch and "
          "timm) used in this study."),

    ("refs", "References"),
]

TABLES = {
    "t1": {
        "caption": "Table 1 Source-grouped data split. Sources are original photographs; no "
                   "source appears in more than one subset.",
        "header": ["Subset", "Images", "Sources"],
        "rows": [
            ["Train", "61,559", "32,926"],
            ["Validation", "8,698", "4,702"],
            ["Test", "17,610", "9,404"],
            ["Total", "87,867", "47,032"],
        ],
        "widths": [2.6, 2.4, 2.4],
    },
    "t2": {
        "caption": "Table 2 Test accuracy (%) on the 18-condition degradation battery, mean over "
                   "eight seeds (standard deviation in parentheses). Blur = Gaussian blur "
                   "radius; Bright = brightness factor; Occ. = occlusion ratio; Res. aug. = "
                   "resolution augmentation.",
        "header": ["Condition", "Baseline", "Center loss", "SE", "AugMix", "Res. aug."],
        "rows": [
            ["Clean", "99.69 (0.02)", "99.63 (0.06)", "99.71 (0.05)", "99.66 (0.05)", "99.66 (0.05)"],
            ["112 px", "92.62 (1.49)", "92.35 (1.69)", "91.54 (1.98)", "96.68 (0.79)", "99.65 (0.04)"],
            ["56 px", "63.63 (3.86)", "63.20 (4.32)", "56.84 (6.25)", "86.46 (2.88)", "99.38 (0.12)"],
            ["28 px", "18.79 (2.72)", "17.95 (3.06)", "19.09 (4.14)", "50.88 (9.93)", "79.51 (4.31)"],
            ["14 px", "3.83 (1.21)", "3.63 (0.96)", "2.93 (0.21)", "10.83 (3.56)", "8.02 (2.55)"],
            ["Blur 2", "69.69 (4.34)", "67.07 (4.83)", "61.25 (6.27)", "88.49 (2.32)", "99.42 (0.15)"],
            ["Blur 4", "23.03 (3.39)", "19.33 (3.25)", "23.34 (5.67)", "64.90 (6.99)", "88.57 (4.18)"],
            ["Blur 6", "9.25 (2.07)", "7.59 (2.15)", "7.30 (1.73)", "32.79 (6.26)", "35.16 (6.16)"],
            ["Blur 8", "4.95 (1.66)", "4.07 (1.11)", "3.48 (0.52)", "16.35 (3.56)", "12.61 (2.89)"],
            ["Bright 0.3", "94.00 (1.76)", "92.12 (5.29)", "90.61 (5.40)", "93.01 (3.35)", "96.96 (0.94)"],
            ["Bright 0.5", "99.37 (0.08)", "99.05 (0.27)", "99.24 (0.24)", "99.26 (0.17)", "99.34 (0.12)"],
            ["Bright 0.7", "99.67 (0.02)", "99.53 (0.07)", "99.66 (0.07)", "99.61 (0.02)", "99.60 (0.05)"],
            ["Bright 1.5", "99.32 (0.10)", "99.22 (0.15)", "99.26 (0.10)", "99.28 (0.12)", "99.18 (0.08)"],
            ["Bright 1.8", "97.38 (0.17)", "97.33 (0.52)", "97.19 (0.56)", "97.54 (0.42)", "97.11 (0.35)"],
            ["Occ. 0.2", "99.56 (0.03)", "99.40 (0.05)", "99.58 (0.06)", "99.53 (0.07)", "99.44 (0.05)"],
            ["Occ. 0.3", "99.19 (0.11)", "98.79 (0.26)", "99.21 (0.11)", "99.17 (0.12)", "98.92 (0.10)"],
            ["Occ. 0.4", "97.97 (0.34)", "96.07 (1.35)", "98.07 (0.33)", "97.90 (0.48)", "97.30 (0.29)"],
            ["Occ. 0.5", "93.14 (1.65)", "86.71 (3.95)", "93.26 (1.33)", "92.89 (2.14)", "91.41 (1.28)"],
        ],
        "widths": [1.5, 1.3, 1.3, 1.1, 1.2, 1.3],
    },
    "t3": {
        "caption": "Table 3 Paired difference from the baseline in percentage points. "
                   "* p < 0.05, ** p < 0.01 (two-sided Wilcoxon, uncorrected). Center Loss at "
                   "λ = 0.01 and 0.001 uses three seeds; all other rows use eight.",
        "header": ["Method", "112 px", "56 px", "Blur 4", "Occlusion 0.5"],
        "rows": [
            ["Center loss 0.003", "−0.26", "−0.43", "−3.70", "−6.43**"],
            ["Center loss 0.01", "−0.73", "+1.74", "−3.63", "−9.06"],
            ["Center loss 0.001", "+0.40", "+1.73", "+1.41", "−4.14"],
            ["SE attention", "−1.08", "−6.79*", "+0.31", "+0.12"],
            ["AugMix", "+4.06**", "+22.83**", "+41.88**", "−0.25"],
            ["Res. aug.", "+7.03**", "+35.75**", "+65.54**", "−1.73"],
        ],
        "widths": [2.2, 1.2, 1.2, 1.2, 1.7],
    },
}

REFERENCES = [
    "Gehlot, M., Saxena, R.K., Gandhi, G.C.: “Tomato-Village”: a dataset for end-to-end tomato disease detection in a real-world environment. Multimedia Systems (2023). https://doi.org/10.1007/s00530-023-01158-y",
    "Wen, Y., Zhang, K., Li, Z., Qiao, Y.: A discriminative feature learning approach for deep face recognition. In: Computer Vision – ECCV 2016, pp. 499–515. Springer, Cham (2016)",
    "Mohanty, S.P., Hughes, D.P., Salathé, M.: Using deep learning for image-based plant disease detection. Frontiers in Plant Science 7, 1419 (2016)",
    "Pacal, I., Kunduracioglu, I., Alma, M.H., Deveci, M., Kadry, S., Nedoma, J., Slany, V., Martinek, R.: A systematic review of deep learning techniques for plant diseases. Artificial Intelligence Review 57, 304 (2024)",
    "Verma, A., Shekhar, S., Garg, H.: Plant disease classification using deep learning framework. In: 2022 International Conference on Computational Intelligence and Sustainable Engineering Solutions, pp. 512–518. IEEE (2022)",
    "Saleem, M.H., Khanchi, S., Potgieter, J., Arif, K.M.: Image-based plant disease identification by deep learning meta-architectures. Plants 9(11), 1451 (2020)",
    "Mustafa, H., Umer, M., Hafeez, U., Hameed, A., Sohaib, A., Ullah, S., Madni, H.A.: Pepper bell leaf disease detection and classification using optimized convolutional neural network. Multimedia Tools and Applications 82(8), 12065–12080 (2023)",
    "Karthikeyan, S., Charan, R., Narayanan, S., Jani Anbarasi, L.: Enhanced plant disease classification with attention-based convolutional neural network using squeeze and excitation mechanism. Frontiers in Artificial Intelligence 8, 1640549 (2025)",
    "Gunasekaran, H., Rajkumar, S., Lincy Kirubhadharsini, B.: A biologically structured hierarchical vision transformer-CNN framework for robust tomato leaf disease classification. Frontiers in Artificial Intelligence 9, 1880070 (2026)",
    "Lin, T.-Y., RoyChowdhury, A., Maji, S.: Bilinear CNN models for fine-grained visual recognition. In: IEEE International Conference on Computer Vision, pp. 1449–1457. IEEE (2015). https://doi.org/10.1109/ICCV.2015.170",
    "Schroff, F., Kalenichenko, D., Philbin, J.: FaceNet: a unified embedding for face recognition and clustering. In: IEEE Conference on Computer Vision and Pattern Recognition, pp. 815–823. IEEE (2015)",
    "Hu, J., Shen, L., Sun, G.: Squeeze-and-excitation networks. In: IEEE Conference on Computer Vision and Pattern Recognition, pp. 7132–7141. IEEE (2018)",
    "Woo, S., Park, J., Lee, J.-Y., Kweon, I.S.: CBAM: convolutional block attention module. In: Computer Vision – ECCV 2018, pp. 3–19. Springer, Cham (2018)",
    "Chen, J., Zhang, D., Suzauddola, M., Nanehkaran, Y.A., Sun, Y.: Identification of plant disease images via a squeeze-and-excitation MobileNet model and twice transfer learning. IET Image Processing 15(5), 1115–1127 (2021)",
    "Hendrycks, D., Dietterich, T.: Benchmarking neural network robustness to common corruptions and perturbations. arXiv:1703.06877 (2019)",
    "Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F.A., Brendel, W.: ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. arXiv:1811.12231 (2019)",
    "Hughes, D.P., Salathé, M.: An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060 (2015)",
    "He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: IEEE Conference on Computer Vision and Pattern Recognition, pp. 770–778. IEEE (2016)",
    "Wightman, R.: PyTorch image models. GitHub (2019). https://github.com/rwightman/pytorch-image-models",
    "Kingma, D.P., Ba, J.: Adam: a method for stochastic optimization. arXiv:1412.6980 (2015)",
    "Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D.: Grad-CAM: visual explanations from deep networks via gradient-based localization. In: IEEE International Conference on Computer Vision, pp. 618–626. IEEE (2017)",
    "Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., Batra, N.: PlantDoc: a dataset for visual plant disease detection. In: 7th ACM IKDD CoDS and 25th COMAD, pp. 249–253. ACM (2020)",
    "Moupojou, E., Tagne, A., Retraint, F., Tadonkemwa, A., Wilfried, D., Tapamo, H., Nkenlifack, M.: FieldPlant: a dataset of field plant images for plant disease detection and classification with deep learning. IEEE Access 11, 35398–35410 (2023)",
    "Hendrycks, D., Mu, N., Cubuk, E.D., Zoph, B., Gilmer, J., Lakshminarayanan, B.: AugMix: a simple data processing method to improve robustness and uncertainty. arXiv:1912.02781 (2020)",
    "Zhang, R.: Making convolutional networks shift-invariant again. In: 36th International Conference on Machine Learning, pp. 7324–7334. PMLR (2019)",
    "Deng, J., Guo, J., Xue, N., Zafeiriou, S.: ArcFace: additive angular margin loss for deep face recognition. In: IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 4690–4699. IEEE (2019)",
    "Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., Krishnan, D.: Supervised contrastive learning. In: Advances in Neural Information Processing Systems 33, pp. 18661–18673 (2020)",
    "Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., Wichmann, F.A.: Shortcut learning in deep neural networks. Nature Machine Intelligence 2, 665–673 (2020)",
]
