import matplotlib.pyplot as plt
from PIL import Image
import glob

normal_img_path = glob.glob('dataSet/chest_xray/test/NORMAL/*.jpeg')[0]
pneumonia_img_path = glob.glob('dataSet/chest_xray/test/PNEUMONIA/*.jpeg')[0]

normal_img = Image.open(normal_img_path)
pneumonia_img = Image.open(pneumonia_img_path)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(normal_img, cmap='gray')
axes[0].set_title('Normal')
axes[0].axis('off')

axes[1].imshow(pneumonia_img, cmap='gray')
axes[1].set_title('Pneumonia')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('presentation/figures/sample_images.png', bbox_inches='tight', dpi=150)
plt.savefig('rapport/figures/sample_images.png', bbox_inches='tight', dpi=150)
