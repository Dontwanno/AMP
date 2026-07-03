import os
import glob
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from tqdm import tqdm

import os

def get_max_workers():
    # 1. Check for Slurm's allocated CPUs (DelftBlue standard)
    slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK')
    if slurm_cpus is not None:
        print(f"Detected Slurm allocation: {slurm_cpus} CPUs")
        return int(slurm_cpus)
    
    # 2. Fallback: OS scheduler affinity (Linux only, very accurate)
    try:
        affinity_cpus = len(os.sched_getaffinity(0))
        print(f"Detected OS affinity: {affinity_cpus} CPUs")
        return affinity_cpus
    except AttributeError:
        raise RuntimeError("Could not determine CPU count. Please check your Slurm allocation.")

class VoDMaskDataset(Dataset):
    def __init__(self, image_paths, output_dir, transform=None):
        self.output_dir = output_dir
        self.transform = transform
        
        # Only process images that don't have a generated mask yet
        self.pending_paths = []
        for p in image_paths:
            base_name = os.path.splitext(os.path.basename(p))[0]
            out_path = os.path.join(self.output_dir, f"{base_name}.npy")
            if not os.path.exists(out_path):
                self.pending_paths.append(p)
                
    def __len__(self):
        return len(self.pending_paths)
        
    def __getitem__(self, idx):
        img_path = self.pending_paths[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        
        img = Image.open(img_path).convert("RGB")
        
        if self.transform:
            img_tensor = self.transform(img)
            
        return img_tensor, base_name

def collate_fn(batch):
    # Mask R-CNN expects a List of Tensors, not a stacked tensor 
    # (unless they are all identical sizes, but List[Tensor] is safer/standard)
    images = [item[0] for item in batch]
    base_names = [item[1] for item in batch]
    return images, base_names

def generate_all_masks(image_dir, output_dir, local_weights_path, batch_size=4, num_workers=4):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing Mask R-CNN V2 on {device}...")
    
    # 1. Setup Model
    model = maskrcnn_resnet50_fpn_v2(weights=None)
    if os.path.exists(local_weights_path):
        state_dict = torch.load(local_weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print("Successfully loaded local weights.")
    else:
        print(f"CRITICAL ERROR: Weights file not found at {local_weights_path}")
        return

    model.to(device)
    model.eval()

    # 2. Define Mapping and Thresholds
    target_classes = {
        3: 0,  # Car      -> Channel 0
        1: 1,  # Person   -> Channel 1
        2: 2,  # Bicycle  -> Channel 2
    }
    thresholds = {3: 0.5, 1: 0.5, 2: 0.3}

    # standard transform for MaskRCNN is just ToTensor (scales to 0-1)
    preprocess = transforms.ToTensor()

    # 3. Setup DataLoader
    image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpg')))
    dataset = VoDMaskDataset(image_paths, output_dir, transform=preprocess)
    
    if len(dataset) == 0:
        print("All masks already generated!")
        return
        
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        collate_fn=collate_fn,
        pin_memory=True # Speeds up transfer to GPU
    )

    print(f"Found {len(image_paths)} images. {len(dataset)} pending. Generating in batches of {batch_size}...")

    # 4. Batch Inference Loop
    with torch.no_grad():
        for images, base_names in tqdm(dataloader, desc="Generating Masks"):
            # Move images to GPU
            images = [img.to(device) for img in images]
            
            # Predict (Returns a list of dictionaries)
            predictions = model(images)
            
            for j, pred in enumerate(predictions):
                # Process entirely on the GPU for massive speedups
                _, h, w = images[j].shape
                instance_map = torch.zeros((h, w, 3), dtype=torch.float32, device=device)
                
                scores = pred['scores']
                labels = pred['labels']
                masks = pred['masks'].squeeze(1) # Shape: (Num_Instances, H, W)

                for coco_id, channel in target_classes.items():
                    thresh = thresholds[coco_id]
                    
                    # Create boolean mask for valid instances of this class
                    valid_idx = (labels == coco_id) & (scores >= thresh)
                    
                    if valid_idx.any():
                        valid_masks = masks[valid_idx]
                        # Reshape scores to broadcast against masks: (N) -> (N, 1, 1)
                        valid_scores = scores[valid_idx].view(-1, 1, 1) 
                        
                        # Weight the masks by their confidence score
                        weighted_masks = valid_masks * valid_scores
                        
                        # Take the maximum across all instances of this class
                        max_mask_for_class, _ = torch.max(weighted_masks, dim=0)
                        
                        # Apply to our 3-channel map
                        instance_map[:, :, channel] = max_mask_for_class

                # Move back to CPU, convert to uint8, and save
                instance_map_uint8 = (instance_map * 255.0).to(torch.uint8).cpu().numpy()
                out_path = os.path.join(output_dir, f"{base_names[j]}.npy")
                np.save(out_path, instance_map_uint8)

            del predictions
            torch.cuda.empty_cache()

if __name__ == "__main__":
    USER = os.environ.get("USER")

    # This is necessary to avoid memory errors on DelftBlue
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Update these paths to match your dataset location on DelftBlue
    IMG_DIR = "data/view_of_delft/lidar/training/image_2"
    OUT_DIR = f"/scratch/{USER}/vod_masks"
    WEIGHTS_FILE = "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
    
    # You might need to tune batch_size and num_workers depending on the specific GPU node 
    # you request on DelftBlue (e.g., A100s can handle larger batches than V100s).
    num_workers = get_max_workers()
    generate_all_masks(IMG_DIR, OUT_DIR, WEIGHTS_FILE, batch_size=2, num_workers=2)