# Agreed abstract (reference for the rewrite)

Few public image datasets are naturally partitioned across parties, so image vertical federated learning (VFL) methods are mostly evaluated on synthetic splits of centralized datasets. Such splits can make parties strongly complementary: on CIFAR-100, four quadrants give 17 to 22 accuracy points more than one with frozen encoders. We curate three natural benchmarks from existing datasets, in which parties hold different observations of each entity (satellite revisits, two satellite sensors, and a clinical and a dermoscopic photograph of each skin lesion). Their parties are far less complementary. On these benchmarks, we compare the main VFL methods with FedOnce-FM, in which each party uploads frozen features of a public foundation model once. No tested method without a foundation encoder beats it on the primary metric; on VertiBench Satellite, it leads the reproduced split learning by 4.3 accuracy points. Adapting the foundation encoder by split learning, about a thousand messages with every party online, brought at most a small gain on the satellite benchmarks (under 2 points on VertiBench Satellite, uncertain on WorldStrat). On dermatology, where it helped, parties that adapted their encoders locally without labels before a single upload came within 1 point of it in an exploratory variant. Image VFL methods should therefore be judged on natural views, against one upload of frozen or locally adapted features.

## Must appear in the body
- Opening claim cited: wu2024vertibench, liu2024vfl (Sec. 6.4), optionally wu2025vflpractice.
- Folds grouped by site or lesion; benchmarks curated from existing datasets (VertiBench is the source of the Satellite set).
- Complementarity (all parties vs one): VB +3.6, WS +0.3, MILK +2.8; not a controlled comparison with CIFAR.
- +4.3 is frozen CLIP-L vs ResNet-18 split learning; 95% CIs.
- Dermatology: LoRA +4.56 (p = 0.017) vs same-encoder frozen, +3.2 (p = 0.10) vs best frozen.
- Local SimCLR: exploratory unanchored variant, -0.53 [-3.76, 2.71]; pre-specified anchored variant +1.62 over frozen (p = 0.056, ratio 1/3).
- CIFAR local SimCLR (stage 35): recovers 35% of the LoRA gain at 4q, 34% at 1q; gap not attributed to interaction.
- Never claim interaction pays on synthetic data.
