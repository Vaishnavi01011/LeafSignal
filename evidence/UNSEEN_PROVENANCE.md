# Image provenance and attribution

All six photos were selected for testing, not training. For the three older parity examples, overlap with the public source datasets has not been verified; they demonstrate notebook-to-application agreement only. The later external photos have documentary capture dates after the original PlantVillage and PlantDoc datasets; their bytes differed from the parity inputs and from one another. An exhaustive dataset membership search was not performed.

## Parity images

| File in evidence/parity_images | Source description | Author and source | License |
|---|---|---|---|
| parity_1.jpg | Corn common rust | Daren Mueller, Iowa State University / Bugwood; [Wikimedia source](https://commons.wikimedia.org/wiki/File:Puccinia_sorghi_Schwein._5465568.jpg) | [CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/) |
| parity_2.jpg | Grape black rot | Clemson University - USDA Cooperative Extension Slide Series, Bugwood.org; [Wikimedia source](https://commons.wikimedia.org/wiki/File:Guignardia_bidwellii_(black_rot)_on_grape_1.jpg) | [CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/) |
| parity_3.jpg | Potato late blight | Howard F. Schwartz, Colorado State University / Bugwood; [Wikimedia source](https://commons.wikimedia.org/wiki/File:Late_blight_on_potato_leaf_2.jpg) | [CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/) |

## External images (unseen test)

| File in evidence/unseen | Documented date / description | Author and source | License |
|---|---|---|---|
| apple.jpg | 6 March 2024; apple scab | Ian Dickie; [Wikimedia/iNaturalist source](https://commons.wikimedia.org/wiki/File:Venturia_inaequalis_355533332.jpg) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| squash.jpg | 25 August 2024; pumpkin leaf with powdery mildew | Schlaghecken Josef; [Wikimedia source](https://commons.wikimedia.org/wiki/File:K%C3%BCrbis-Cucurbita-Echter_Mehltau-Golovinomyces-4-JS.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| tomato.jpg | 25 October 2022; tomato leaf, disease unconfirmed | Oyedele Samuel Idowu; [Wikimedia source](https://commons.wikimedia.org/wiki/File:Tomato_Leaf_Shot.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

Images renamed for testing. External test source files were downloaded unchanged; the inference pipeline resizes a copy in memory. The parity export preserves the exact bytes used for both predictions. If conversion is needed, the export cell records it. Source licensing applies to the images, not the project's code. No image source endorses this work.
