import swanlab


def log_images(loader, num_images=16, caption_prefix="Label", image_size=None):
    """
    记录数据加载器中的前N张图像到SwanLab

    Args:
        loader: 数据加载器
        num_images: 要记录的图像数量
        caption_prefix: 图像标题前缀
        image_size: 图像显示尺寸 (width, height)
    """
    images_logged = 0
    logged_images = []

    for images, labels in loader:
        for i in range(images.shape[0]):
            if images_logged < num_images:
                image_kwargs = {"caption": f"{caption_prefix}: {labels[i]}"}
                if image_size is not None:
                    image_kwargs["size"] = image_size

                logged_images.append(swanlab.Image(images[i], **image_kwargs))
                images_logged += 1
            else:
                break
        if images_logged >= num_images:
            break

    dataset_name = caption_prefix.split("-")[0] if "-" in caption_prefix else caption_prefix
    swanlab.log({f"{dataset_name}-Preview": logged_images})