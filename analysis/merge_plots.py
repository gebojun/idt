import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image


BASE_OUTPUT_DIR = "result"


MODELS = [
    ('SVM', 'svm'),  
    ('CatBoost', 'catboost'), 
    ('TabPFN', 'tabpfn') 
]


def crop_image(image_path):
    """
    读取图片并将其从中间裁剪为左右两部分 (验证集部分, 测试集部分)
    """
    if not os.path.exists(image_path):
        print(f"错误: 找不到文件 {image_path}")
        return None, None


    img = Image.open(image_path)
    width, height = img.size

    mid_point = width // 2
    img_val = img.crop((0, 0, mid_point, height))
    img_test = img.crop((mid_point, 0, width, height))

    return img_val, img_test


def merge_plots():
    print("开始合并模型图像...")

    val_images = []
    test_images = []

    for model_dir, file_prefix in MODELS:
        img_path = os.path.join(BASE_OUTPUT_DIR, model_dir, f"{file_prefix}_final_model.png")
        print(f"处理图片: {img_path}")

        val_img, test_img = crop_image(img_path)

        if val_img is None:
            print("合并失败：缺少必要的文件。请确保您已经运行了 SVM, CatBoost 和 TabPFN 模型。")
            return

        val_images.append(val_img)
        test_images.append(test_img)


    w, h = val_images[0].size

    total_width = w * 3
    total_height = h * 2

    new_im = Image.new('RGB', (total_width, total_height), (255, 255, 255))

    for i, img in enumerate(val_images):
        new_im.paste(img, (i * w, 0))

    for i, img in enumerate(test_images):
        new_im.paste(img, (i * w, h))

    output_path = os.path.join(BASE_OUTPUT_DIR, "merged_model_comparison.png")
    new_im.save(output_path, quality=95)
    print(f"\n成功！合并后的图片已保存至: {output_path}")

    plt.figure(figsize=(18, 10))
    plt.imshow(new_im)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    merge_plots()