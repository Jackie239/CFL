import torch
import os
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torchvision.transforms as transforms
import torch.nn as nn
import random
import glob

from PIL import Image, ImageEnhance

def getNoise(height=600, width=1138):
    noiseFloderPath = 'loss_hsic/augmentation/PerlinNoiseMaps'
    listMaps = []
    listImage = []
    for ext in ['jpg', 'png', 'jpeg']:
        listMaps.extend(glob.glob(
            os.path.join(noiseFloderPath, '*.{}'.format(ext))))
    for img_path in listMaps:
        img_original = cv2.imread(img_path)
        height_scale = height / img_original.shape[0]
        width_scale = width / img_original.shape[1]
        img_resized = cv2.resize(img_original, dsize=None, fx=width_scale, fy=height_scale)
        listImage.append(img_resized)

    return np.array(listImage)


def bright_dark(img, Br = 1.0):
    """
    Args:
        img(ndarray): BGR, 0-255
        Br(ndarray): one of 0.5, 0.8, 1.0, 1.3, 1.9
            源域是daylight， 大于1.0的Br也许是不需要的
    Returns:
        img_opcv(ndarray): brightness enhanced image
    """
    # to RGB
    img_pil = Image.fromarray(cv2.cvtColor(img.astype(np.uint8),cv2.COLOR_BGR2RGB))
    # to Image object
    enh_bri = ImageEnhance.Brightness(img_pil)
    # brightness enhance
    img_pil_br = enh_bri.enhance(Br)
    # to ndarray, BGR
    img_opcv = cv2.cvtColor(np.asarray(img_pil_br),cv2.COLOR_RGB2BGR)
    return img_opcv


def parallel_bright_dark(imgs, Br_list):
    """
    enhance images parallely
    args:
        imgs(ndarray): [B,H,W,C], 0-255, BGR
        factor(ndarray): [B,]

    return:
        imgs_enhanced(ndarray): [B,H,W,C], 0-255, BGR
    """

    bs = imgs.shape[0]
    # with Pool() as pool:
    #     # 使用starmap传递多个参数
    #     results = pool.starmap(bright_dark, [(imgs[i], Br_list[i]) for i in range(bs)])
    # imgs_enhanced = np.stack(results, axis=0)
    tempList = []
    for i in range(bs):
        tempList.append(bright_dark(imgs[i], Br_list[i]))

    imgs_enhanced = np.stack(tempList, axis=0)
    return imgs_enhanced


def addPerlinNoise(img1, img2, alpha):
    """
    add perlin noise on image
    Args:
        img1(ndarray, BGR, H,W,C, 0-255): original image
        img2(ndarray, BGR, H,W,C, 0-255): noise map
        alpha(ndarray): perlin noise factor, one of 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0

    Returns:
        img_add(ndarray, BGR, H,W,C, 0-255): image with perlin noise
    """
    h, w, _ = img1.shape
    # unify sizes of img1 and img2
    img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)

    beta = 1 - alpha
    gamma = 0
    img_add = cv2.addWeighted(img1, alpha, img2, beta, gamma)
    return img_add


def parallel_addPerlinNoise(imgs, perlinNoiseMap, alpha_list):
    """
    enhance images parallely
    args:
        imgs(ndarray): [B,H,W,C], 0-255, BGR
        alpha_list(ndarray): [B,]
        perlinNoiseMap(ndarray): [B,H,W,C], 0-255, BGR

    return:
        imgs_enhanced(ndarray): [B,H,W,C], 0-255, BGR
    """

    bs = imgs.shape[0]
    # with Pool() as pool:
    #     # 使用starmap传递多个参数
    #     results = pool.starmap(
    #         addPerlinNoise, [(imgs[i], perlinNoiseMap[i], alpha_list[i]) for i in range(bs)])
    # imgs_enhanced = np.stack(results, axis=0)
    tempList = []
    for i in range(bs):
        tempList.append(addPerlinNoise(imgs[i], perlinNoiseMap[i], alpha_list[i]))

    imgs_enhanced = np.stack(tempList, axis=0)

    return imgs_enhanced


class perlinNoise(nn.Module):

    def __init__(self):
        # ndarray, [B,H,W,C], BGR, 0-255
        self.perlinNoiseMaps = getNoise()
        self.prob = 0.5
        print(">>> using perlin noise in augmentation")
        print(">>> perlin noise probability: {}".format(self.prob))
        super(perlinNoise, self).__init__()

    def selectNoiseMap(self, bs):
        # select randomly perlin noise maps
        indexSelect = np.random.randint(low=0, high=len(self.perlinNoiseMaps), size=bs)
        perlinNoiseMapsSelect = np.take(self.perlinNoiseMaps, indexSelect, axis=0)
        return perlinNoiseMapsSelect

    def forward(self, input_origin):
        """
        Synthesize foggy and night data
        args:
            input_origin(ndarray): [b, h, w, c], bgr, 0 - 255
        return:
            image_dark_perlinNoise(ndarray): [b, h, w, c], bgr, 0 - 255
        """
        if random.uniform(0, 1) > self.prob:
            # enhance brightness
            bs = input_origin.shape[0]
            # [B,]
            brightFactor = np.random.uniform(0.1, 0.9, bs)
            image_dark = parallel_bright_dark(input_origin, brightFactor)
            # add perlin noise
            alphaFactor = np.random.uniform(0.1, 0.5, bs)
            image_dark_perlinNoise = parallel_addPerlinNoise(image_dark,
                                                             self.selectNoiseMap(bs),
                                                             alphaFactor)
            return image_dark_perlinNoise
        else:
            return input_origin


class customAugmentation(nn.Module):
    """
    custom data augmentation
    args:
        augFormat: 'AugMix' or 'Sup'
    """
    def __init__(self):
        super(customAugmentation, self).__init__()
        self.transform = perlinNoise()

    def forward(self, input_origin):
        """
            args:
                input_origin(torch.float32): [b,h,w,c], bgr, 0-255
                transform(torchvision.transforms.transforms.*)
            return:
                input_aug(torch.float32): [b, h, w, c]
        """

        # [b, h, w, c], bgr, 0 - 255
        input_aug = self.transform(input_origin.numpy())

        # input_aug = input_aug - np.array([102.9801, 115.9465, 122.7717])
        # input_aug = torch.tensor(input_aug).long()
        # return input_aug
        return torch.from_numpy(input_aug)


if __name__ == '__main__':
    """
    Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    """
    transform = transforms.Compose([
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        # bgr: 102.9801, 115.9465, 122.7717
        transforms.Normalize(mean=[0.4038, 0.4547, 0.4815],
                             std=[1, 1, 1])
    ])
    """
    TEST
    """
    imageIndex = 'M1301_953'
    imagePath = os.path.join('../data/UAVDT_Faster/JPEGImages', '{}.jpg'.format(imageIndex))
    imageArray_data = plt.imread(imagePath).astype(np.float32)
    # rgb -> bgr
    imageArray_data = imageArray_data[:,:,::-1]
    # resize
    ratio = 600.0 / imageArray_data.shape[0]
    imageArray_data_resized = cv2.resize(imageArray_data, None, None, fx=ratio, fy=ratio,
                                         interpolation=cv2.INTER_LINEAR)
    # hwc -> bhwc
    imageArray_data_resized = imageArray_data_resized[np.newaxis, :, :, :]
    # tensor
    imageTensor_data_resized = torch.from_numpy(imageArray_data_resized)
    input_aug = customAugmentation(imageTensor_data_resized, transform)

