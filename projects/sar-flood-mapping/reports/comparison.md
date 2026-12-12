### Resmi bölme

| Yöntem | val IoU | test IoU | bolivia IoU | test sel recall |
|---|---:|---:|---:|---:|
| JRC kalıcı su | 0.270 | 0.351 | 0.065 | 0.000 |
| Otsu (kare başına, VH) | 0.220 | 0.231 | 0.404 | 0.709 |
| Otsu (veri setiyle gelen) | 0.507 | 0.554 | 0.718 | 0.614 |
| Global eşik VH | 0.491 | 0.530 | 0.522 | 0.506 |
| Global eşik VV | 0.465 | 0.464 | 0.441 | 0.471 |
| U-Net (eşik 0.5) | 0.681 | 0.680 | 0.680 | 0.662 |
| U-Net (eşik val'de) | 0.682 | 0.682 | 0.681 | 0.687 |

### Bir olayı dışarıda bırak (11 kat)

| Yöntem | Havuzlanmış IoU | Olay ort. IoU | En kötü olay |
|---|---:|---:|---|
| JRC kalıcı su | 0.285 | 0.243 | Somalia (0.000) |
| Otsu (kare başına, VH) | 0.208 | 0.231 | Ghana (0.090) |
| Otsu (veri setiyle gelen) | 0.495 | 0.515 | Somalia (0.151) |
| Global eşik VH | 0.480 | 0.455 | Somalia (0.139) |
| Global eşik VV | 0.434 | 0.406 | Somalia (0.151) |
| U-Net (eşik 0.5) | 0.603 | 0.587 | Somalia (0.230) |
| U-Net (eşik val'de) | 0.598 | 0.589 | Somalia (0.226) |
