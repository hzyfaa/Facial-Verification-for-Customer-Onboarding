# Decisions Log

Record decisions that change the approach. This makes the
"deviations from proposal" section of the video and report easy to write.

| Date | Decision | Reason | Deviation from proposal? |
|---|---|---|---|
| 2026-11-16 | Use a subset of CASIA-WebFace: 1,000 of the 10,575 identities, 20 images each (20,000 images), chosen with a fixed random seed (42) and split by identity into 700 / 150 / 150 people for train / validation / test. | Extracting embeddings and building pairs for all images was not practical on the team's hardware in the project timeline. A fixed seed keeps the subset reproducible. | Yes. The proposal described the full dataset. |
| 2026-11-16 | Use only CASIA-WebFace, the backup Face Recognition Dataset (V. Patel, Kaggle) was not used. | CASIA-WebFace worked as planned, so the backup was not needed. | No. The proposal named it only as a fallback. |
| 2026-11-19 | Resize CASIA-WebFace crops from 112x112 to 160x160 before feature extraction. | InceptionResNetV1 expects 160x160 face images. | No. The proposal's 160x160 crops referred to the backup dataset. |
