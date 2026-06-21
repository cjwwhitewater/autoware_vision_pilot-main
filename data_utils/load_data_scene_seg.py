#! /usr/bin/env python3
import pathlib
import numpy as np
from typing import Literal
from PIL import Image
import torch
from torch.utils.data import Dataset
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from data_utils.augmentations import Augmentations

class LoadDataSceneSeg():
    def __init__(self, labels_filepath, images_filepath, \
        dataset: Literal['ACDC', 'BDD100K', 'IDDAW', 'MUSES', 'MAPILLARY', 'COMMA10K']):

        self.dataset = dataset

        if(self.dataset != 'ACDC' and self.dataset != 'BDD100K' and  \
           self.dataset != 'IDDAW' and self.dataset != 'MUSES' \
           and self.dataset != 'MAPILLARY' and self.dataset != 'COMMA10K'):
            raise ValueError('Dataset type is not correctly specified')
        
        self.labels = sorted([f for f in pathlib.Path(labels_filepath).glob("*.png")])
        self.images = sorted([f for f in pathlib.Path(images_filepath).glob("*.png")])

        self.num_images = len(self.images)
        self.num_labels = len(self.labels)

        if(self.num_images != self.num_labels):
            raise ValueError('Number of images and ground truth labels are mismatched')
        
        if (self.num_images == 0):
            raise ValueError('No images found - check the root path')
       
        if (self.num_labels == 0):
            raise ValueError('No ground truth masks found - check the root path')
        
        self.train_images = []
        self.train_labels = []
        self.val_images = []
        self.val_labels = []
        
        self.num_train_samples = 0
        self.num_val_samples = 0

        for count in range (0, self.num_images):
    
            if((count+1) % 10 == 0):
                self.val_images.append(str(self.images[count]))
                self.val_labels.append(str(self.labels[count]))
                self.num_val_samples += 1 
            else:
                self.train_images.append(str(self.images[count]))
                self.train_labels.append(str(self.labels[count]))
                self.num_train_samples += 1

    def getItemCount(self):
        return self.num_train_samples, self.num_val_samples
    
    def createGroundTruth(self, input_label):
        # Colourmaps for classes
        sky_colour = (61, 184, 255)
        background_objects_colour = (61, 93, 255)
        road_edge_delimiter_colour = (216, 255, 61)
        unlabelled_colour = (0,0,0)
        vulnerable_living_colour = (255, 61, 61)
        small_mobile_vehicle_colour = (255, 190, 61)
        large_mobile_vehicle_colour = (255, 116, 61)
        foreground_objects_colour = (255, 28, 145)
        road_colour = (0, 255, 220)

        label_np = np.asarray(input_label, dtype=np.uint8)
        num_pixels = label_np.shape[0] * label_np.shape[1]

        background_mask = (
            np.all(label_np == background_objects_colour, axis=2)
            | np.all(label_np == road_edge_delimiter_colour, axis=2)
            | np.all(label_np == unlabelled_colour, axis=2)
            | np.all(label_np == sky_colour, axis=2)
        )
        foreground_mask = (
            np.all(label_np == vulnerable_living_colour, axis=2)
            | np.all(label_np == small_mobile_vehicle_colour, axis=2)
            | np.all(label_np == large_mobile_vehicle_colour, axis=2)
            | np.all(label_np == foreground_objects_colour, axis=2)
        )
        road_mask = np.all(label_np == road_colour, axis=2)

        vis = np.zeros_like(label_np, dtype=np.uint8)
        vis[background_mask] = background_objects_colour
        vis[foreground_mask] = foreground_objects_colour
        vis[road_mask] = road_colour

        ground_truth_background = (background_mask.astype(np.uint8) * 255)
        ground_truth_foreground = (foreground_mask.astype(np.uint8) * 255)
        ground_truth_road = (road_mask.astype(np.uint8) * 255)

        background_class_freq = int(background_mask.sum())
        foreground_class_freq = int(foreground_mask.sum())
        road_class_freq = int(road_mask.sum())

        # Calculate class weights for loss function
        class_weights = []

        background_class_weight = num_pixels/(background_class_freq + 5120)
        class_weights.append(background_class_weight)

        foreground_class_weight = num_pixels/(foreground_class_freq + 5120)
        class_weights.append(foreground_class_weight)

        road_class_weight = num_pixels/(road_class_freq + 5120)
        class_weights.append(road_class_weight)

        # Getting ground truth data
        ground_truth = []
        ground_truth.append(vis)
        ground_truth.append(ground_truth_background)
        ground_truth.append(ground_truth_foreground)
        ground_truth.append(ground_truth_road)

        return ground_truth, class_weights

    def extractROI(self, input_image, input_label):
        if(self.dataset == 'ACDC'):
            input_image = input_image.crop((0, 0, 1919, 990))
            input_label = input_label.crop((0, 0, 1919, 990))
        elif(self.dataset == 'BDD100K'):
            input_image = input_image.crop((0, 0, 1000, 500))
            input_label = input_label.crop((0, 0, 1000, 500))
        elif(self.dataset == 'IDDAW'):
            input_image = input_image.crop((0, 476, 2047, 1500))
            input_label = input_label.crop((0, 476, 2047, 1500))
        elif(self.dataset == 'MUSES'):
            input_image = input_image.crop((0, 0, 1919, 918))
            input_label = input_label.crop((0, 0, 1919, 918))
        elif(self.dataset == 'COMMA10K'):
            input_image_height = input_image.height 
            input_image_width = input_image.width 
            input_image = input_image.crop((0, 0, \
                input_image_width-1, int(input_image_height*(0.7))))
            input_label = input_label.crop((0, 0, \
                input_image_width-1, int(input_image_height*(0.7))))

        return input_image, input_label
    
    def getItemTrain(self, index):
        self.train_image = Image.open(str(self.train_images[index]))
        self.train_label = Image.open(str(self.train_labels[index]))
        
        self.train_image, self.train_label = \
            self.extractROI(self.train_image, self.train_label)
        self.train_ground_truth, self.train_class_weights = \
            self.createGroundTruth(self.train_label)
 
        return np.array(self.train_image), self.train_ground_truth, \
            self.train_class_weights

    def getItemTrainPath(self, index):
        return str(self.train_images[index]), str(self.train_labels[index])
    
    def getItemVal(self, index):
        self.val_image = Image.open(str(self.val_images[index]))
        self.val_label = Image.open(str(self.val_labels[index]))

        self.val_image, self.val_label = \
            self.extractROI(self.val_image, self.val_label)
        self.val_ground_truth, self.val_class_weights = \
            self.createGroundTruth(self.val_label)

        return np.array(self.val_image), self.val_ground_truth, \
            self.val_class_weights
    
    def getItemValPath(self, index):
        return str(self.val_images[index]), str(self.val_labels[index])


class SceneSegTorchDataset(Dataset):
    def __init__(self, labels_filepath, images_filepath, dataset, split='train', apply_augmentations=False):
        if split not in {'train', 'val'}:
            raise ValueError("split must be 'train' or 'val'")

        self.loader = LoadDataSceneSeg(labels_filepath, images_filepath, dataset)
        self.split = split
        self.apply_augmentations = apply_augmentations
        self.image_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        self._augmenter = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_augmenter'] = None
        return state

    def _get_augmenter(self):
        if self._augmenter is None:
            self._augmenter = Augmentations(
                is_train=self.apply_augmentations,
                data_type='SEGMENTATION',
            )
        return self._augmenter

    def __len__(self):
        if self.split == 'train':
            return self.loader.num_train_samples
        return self.loader.num_val_samples

    def __getitem__(self, index):
        if self.split == 'train':
            image, gt, class_weights = self.loader.getItemTrain(index)
        else:
            image, gt, class_weights = self.loader.getItemVal(index)

        gt_hwc = np.stack((gt[1], gt[2], gt[3]), axis=2).astype(np.uint8)
        augmenter = self._get_augmenter()
        image_aug, gt_aug = augmenter.applyTransformSeg(image=image, ground_truth=gt_hwc)

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image_aug.transpose(2, 0, 1))
        ).float() / 255.0
        image_tensor = (image_tensor - self.image_mean) / self.image_std

        gt_tensor = torch.from_numpy(
            np.argmax(gt_aug, axis=2).astype(np.int64)
        )

        sample = {
            'image': image_tensor,
            'mask': gt_tensor,
            'class_weights': torch.tensor(class_weights, dtype=torch.float32),
        }
        return sample
