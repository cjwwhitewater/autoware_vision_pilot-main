## ACDC

#### Academic paper: [https://arxiv.org/abs/2104.13395](https://arxiv.org/abs/2104.13395)

The ACDC dataset is comprised of adverse-condition images with intense presence of a single adverse condition from the set of fog, night time, rain, and snow, alongside ground truth semantic image labels. Although the dataset contains normal-condition recordings of the same scenes at day time and with clear weather - these scenes were not included, to focus on challenging weather/lighting conditions.

Specifications:

- 1080p GoPro Hero 5 camera recording 8-bit RGB images at 30 Hz
- Camera mounted behind the windshield
- Recordings performed in Switzerland, primarily in urban areas but also on highways and in rural regions

### process_acdc.py

Colormap values for unified semantic classes created from the ACDC dataset to SceneSeg format are as follows:


| ACDC Semantic Class | ACDC RGB Label             | SceneSeg Semantic Class | SceneSeg RGB Label        |
| ------------------- | -------------------------- | ----------------------- | ------------------------- |
| Sky                 | #4682B4 rgb(70,130,180)    | Sky                     | #3DB8FF rgb(61, 184, 255) |
| Building            | #464646 rgb(70, 70, 70)    | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Pole                | #999999 rgb(153, 153, 153) | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Traffic Light       | #FAAA1E rgb(250, 170, 30)  | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Traffic Sign        | #DCDC00 rgb(220, 220, 0)   | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Vegetation          | #6B8E23 rgb(107, 142, 35)  | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Terrain             | #98FB98 rgb(152, 251, 152) | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Unlabelled          | #000000 rgb(0,0,0)         | Background Objects      | #3D5DFF rgb(61, 93, 255)  |
| Person              | #DC143C rgb(220, 20, 60)   | Vulnerable Living       | #FF3D3D rgb(255, 61, 61)  |
| Rider               | #FF0000 rgb(255, 0, 0)     | Small Mobile Vehicle    | #FFBE3D rgb(255, 190, 61) |
| Motorcylce          | #0000E6 rgb(0, 0, 230)     | Small Mobile Vehicle    | #FFBE3D rgb(255, 190, 61) |
| Bicycle             | #770B20 rgb(119, 11, 32)   | Small Mobile Vehicle    | #FFBE3D rgb(255, 190, 61) |
| Car                 | #00008E rgb(0, 0, 142)     | Large Mobile Vehicle    | #FF743D rgb(255, 116, 61) |
| Truck               | #000046 rgb(0, 0, 70)      | Large Mobile Vehicle    | #FF743D rgb(255, 116, 61) |
| Bus                 | #003C64 rgb(0, 60, 100)    | Large Mobile Vehicle    | #FF743D rgb(255, 116, 61) |
| Train               | #005064 rgb(0, 80, 100)    | Large Mobile Vehicle    | #FF743D rgb(255, 116, 61) |
| Wall                | #66669C rgb(102, 102, 156) | Road Edge Delimiter     | #D8FF3D rgb(216, 255, 61) |
| Fence               | #BE9999 rgb(190, 153, 153) | Road Edge Delimiter     | #D8FF3D rgb(216, 255, 61) |
| Road                | #804080 rgb(128, 64, 128)  | Road                    | #00FFDC rgb(0, 255, 220)  |
