from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None  # pillow is optional; only needed if XML lacks image size

VOC_CATEGORIES = [
    {"id": 1, "name": "aeroplane", "supercategory": "none"},
    {"id": 2, "name": "bicycle", "supercategory": "none"},
    {"id": 3, "name": "bird", "supercategory": "none"},
    {"id": 4, "name": "boat", "supercategory": "none"},
    {"id": 5, "name": "bottle", "supercategory": "none"},
    {"id": 6, "name": "bus", "supercategory": "none"},
    {"id": 7, "name": "car", "supercategory": "none"},
    {"id": 8, "name": "cat", "supercategory": "none"},
    {"id": 9, "name": "chair", "supercategory": "none"},
    {"id": 10, "name": "cow", "supercategory": "none"},
    {"id": 11, "name": "diningtable", "supercategory": "none"},
    {"id": 12, "name": "dog", "supercategory": "none"},
    {"id": 13, "name": "horse", "supercategory": "none"},
    {"id": 14, "name": "motorbike", "supercategory": "none"},
    {"id": 15, "name": "person", "supercategory": "none"},
    {"id": 16, "name": "pottedplant", "supercategory": "none"},
    {"id": 17, "name": "sheep", "supercategory": "none"},
    {"id": 18, "name": "sofa", "supercategory": "none"},
    {"id": 19, "name": "train", "supercategory": "none"},
    {"id": 20, "name": "tvmonitor", "supercategory": "none"},
]

# VOC class name -> COCO class name (COCO uses slightly different names)
VOC_TO_COCO_NAME = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "sofa": "couch",
    "tvmonitor": "tv",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
}


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _find_image_by_stem(img_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = img_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _find_image_by_stem_in_dirs(img_dirs: list[Path], stem: str) -> Path | None:
    for img_dir in img_dirs:
        if not img_dir.exists():
            continue
        found = _find_image_by_stem(img_dir, stem)
        if found is not None:
            return found
    return None


def _get_image_size_from_file(path: Path) -> tuple[int, int]:
    if Image is None:
        raise RuntimeError(
            "Pillow (PIL) is required to read image size when XML size is missing. "
            "Install pillow or ensure VOC XML includes <size>."
        )
    with Image.open(path) as img:
        w, h = img.size
    return int(w), int(h)


def _voc_bbox_to_coco_xywh(
    *,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: int,
    img_h: int,
    assume_1_indexed_inclusive: bool = True,
) -> tuple[float, float, float, float] | None:
    if img_w <= 0 or img_h <= 0:
        return None

    if assume_1_indexed_inclusive:
        x1 = xmin - 1.0
        y1 = ymin - 1.0
        x2 = xmax - 1.0
        y2 = ymax - 1.0
    else:
        x1, y1, x2, y2 = xmin, ymin, xmax, ymax

    x1 = max(0.0, min(float(img_w - 1), x1))
    y1 = max(0.0, min(float(img_h - 1), y1))
    x2 = max(0.0, min(float(img_w - 1), x2))
    y2 = max(0.0, min(float(img_h - 1), y2))
    if x2 < x1 or y2 < y1:
        return None

    w = x2 - x1 + 1.0
    h = y2 - y1 + 1.0
    if w <= 0.0 or h <= 0.0:
        return None
    return (x1, y1, w, h)


def _parse_voc_xml(xml_path: Path) -> dict[str, Any]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.findtext("width", default="0")) if size is not None else 0
    height = int(size.findtext("height", default="0")) if size is not None else 0

    objects: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if not name:
            continue
        difficult = int(obj.findtext("difficult", default="0") or 0)
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = float(bnd.findtext("xmin"))
            ymin = float(bnd.findtext("ymin"))
            xmax = float(bnd.findtext("xmax"))
            ymax = float(bnd.findtext("ymax"))
        except Exception:
            continue
        objects.append(
            {
                "name": name,
                "difficult": difficult,
                "bbox_voc": (xmin, ymin, xmax, ymax),
            }
        )

    return {"width": width, "height": height, "objects": objects}


def _validate_coco(mixed: dict[str, Any]) -> None:
    image_ids = {img["id"] for img in mixed.get("images", [])}
    cat_ids = {cat["id"] for cat in mixed.get("categories", [])}
    ann_ids: set[int] = set()

    for ann in mixed.get("annotations", []):
        if ann["id"] in ann_ids:
            raise ValueError(f"Duplicate annotation id: {ann['id']}")
        ann_ids.add(ann["id"])
        if ann["image_id"] not in image_ids:
            raise ValueError(f"Dangling annotation image_id: {ann['image_id']}")
        if ann["category_id"] not in cat_ids:
            raise ValueError(f"Unknown annotation category_id: {ann['category_id']}")


def voc_with_coco_replace_to_coco(
    voc_root: str | Path,
    year: str,
    split: str,
    coco_ann_json: str | Path,
    coco_img_dir: str | Path,
    output_json: str | Path,
    output_img_dir: str | Path,
    voc_class_to_replace: str = "aeroplane",
    coco_class_to_use: str = "orange",
    limit_coco_imgs: int | None = None,
    *,
    coco_sample_seed: int | None = None,
    skip_voc_difficult: bool = True,
    drop_voc_images_with_replaced_class: bool = False,
    include_mapped_coco_categories: bool = True,
    voc_file_prefix: str = "",
    coco_file_prefix: str = "",
    overwrite_images: bool = False,
    copy_images: bool = True,
) -> dict[str, Any]:
    """
    基于 VOC 数据集，直接替换一个类为 COCO 的指定类，并转换为 COCO 格式。
    :param voc_root: VOC 数据集根目录：
      - 标准 VOC: VOCdevkit（包含 VOC{year}/Annotations 等）
      - Ultralytics VOC: VOC/images（其中 VOCdevkit 在子目录里，图片可能已被移动到 train2012/val2012 等）
    :param split: 数据集拆分，例如 'train' 或 'val'
    :param coco_ann_json: COCO 注解 JSON 文件路径（例如 instances_train2017.json）
    :param coco_img_dir: COCO 图像文件夹（例如 train2017/）
    :param output_json: 输出混合 COCO JSON 路径
    :param output_img_dir: 输出图像文件夹（将复制 VOC 和 COCO 图像）
    :param voc_class_to_replace: 要替换的 VOC 类名
    :param coco_class_to_use: 要使用的 COCO 类名
    :param limit_coco_imgs: 可选，限制从 COCO 提取的图像数量
    """
    voc_root = Path(voc_root)
    coco_ann_json = Path(coco_ann_json)
    coco_img_dir = Path(coco_img_dir)
    output_json = Path(output_json)
    output_img_dir = Path(output_img_dir)

    # 兼容两种 VOC 目录结构：
    # 1) 标准: <voc_root>/VOC{year}/...
    # 2) Ultralytics: <voc_root>/VOCdevkit/VOC{year}/... 且图片可能被移动到 <voc_root>/train{year}/val{year}/...
    if (voc_root / "VOCdevkit" / f"VOC{year}").exists():
        voc_devkit_root = voc_root / "VOCdevkit"
    else:
        voc_devkit_root = voc_root

    ann_dir = voc_devkit_root / f"VOC{year}" / "Annotations"
    img_dir = voc_devkit_root / f"VOC{year}" / "JPEGImages"
    set_dir = voc_devkit_root / f"VOC{year}" / "ImageSets" / "Main"
    img_set_file = set_dir / f"{split}.txt"

    if not img_set_file.exists():
        raise FileNotFoundError(f"VOC split file not found: {img_set_file}")

    with img_set_file.open("r", encoding="utf-8") as f:
        img_ids = [line.strip() for line in f.readlines() if line.strip()]

    categories = copy.deepcopy(VOC_CATEGORIES)
    voc_name_to_id = {cat["name"]: cat["id"] for cat in VOC_CATEGORIES}

    # 找到要替换的 VOC 类 ID
    voc_cat_id = voc_name_to_id.get(voc_class_to_replace)
    if voc_cat_id is None:
        raise ValueError(f"VOC 类 '{voc_class_to_replace}' 不存在。")

    # 修改类别名称为 COCO 的类
    for cat in categories:
        if cat["id"] == voc_cat_id:
            cat["name"] = coco_class_to_use
            cat["supercategory"] = "none"

    # 加载 COCO 注解
    coco_data = _load_json(coco_ann_json)

    # 找到 COCO 中 coco_class_to_use 的 category_id
    coco_name_to_id = {cat["name"]: cat["id"] for cat in coco_data.get("categories", [])}
    coco_cat_id = coco_name_to_id.get(coco_class_to_use)
    if coco_cat_id is None:
        raise ValueError(f"COCO 类 '{coco_class_to_use}' 不存在。")

    # COCO -> 输出 category_id 映射
    coco_catid_to_out_catid: dict[int, int] = {int(coco_cat_id): int(voc_cat_id)}
    if include_mapped_coco_categories:
        for voc_name, out_id in voc_name_to_id.items():
            if voc_name == voc_class_to_replace:
                continue  # 避免把 VOC 被替换类(如 aeroplane)从 COCO 也带进来导致“假标注”
            coco_name = VOC_TO_COCO_NAME.get(voc_name, voc_name)
            coco_id = coco_name_to_id.get(coco_name)
            if coco_id is None:
                continue
            coco_catid_to_out_catid[int(coco_id)] = int(out_id)

    # 先找出包含目标类(coco_class_to_use)的 COCO 图像
    target_img_ids: set[int] = set()
    for ann in coco_data.get("annotations", []):
        if int(ann.get("category_id")) == int(coco_cat_id):
            target_img_ids.add(int(ann.get("image_id")))

    coco_imgs = [img for img in coco_data.get("images", []) if int(img.get("id")) in target_img_ids]
    coco_imgs.sort(key=lambda x: int(x.get("id", 0)))
    if limit_coco_imgs is not None:
        limit = max(0, int(limit_coco_imgs))
        if coco_sample_seed is None:
            coco_imgs = coco_imgs[:limit]
        else:
            rng = random.Random(int(coco_sample_seed))
            coco_imgs = rng.sample(coco_imgs, k=min(limit, len(coco_imgs)))
        target_img_ids = {int(img.get("id")) for img in coco_imgs}

    # 收集这些图像中“能映射到输出类集合”的注解（至少包括 coco_class_to_use）
    coco_anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        img_id = int(ann.get("image_id"))
        if img_id not in target_img_ids:
            continue
        coco_ann_cat_id = int(ann.get("category_id"))
        if coco_ann_cat_id not in coco_catid_to_out_catid:
            continue
        coco_anns_by_img[img_id].append(ann)

    print(
        f"从 COCO 选择 '{coco_class_to_use}': {len(coco_imgs)} 张图像；"
        f"将导入 {sum(len(v) for v in coco_anns_by_img.values())} 个(映射后的)注解。"
    )

    # 初始化 COCO 结构
    mixed_coco = {
        "info": {
            "description": (
                f"VOC{year} {split} with '{voc_class_to_replace}' replaced by COCO '{coco_class_to_use}'"
            )
        },
        "images": [],
        "annotations": [],
        "categories": categories,
        "licenses": [{"id": 0, "name": "unknown", "url": ""}, *coco_data.get("licenses", [])],
    }

    img_id_counter = 1  # 图像 ID 从 1 开始
    ann_id_counter = 1  # 注解 ID 从 1 开始

    _ensure_dir(output_img_dir)

    # 处理 VOC 数据：添加保留的图像和注解（跳过替换类的注解）
    skipped_missing = 0
    skipped_only_replaced = 0
    skipped_has_replaced = 0
    skipped_bad_bbox = 0

    voc_img_dirs: list[Path] = [img_dir]
    # 如果用户传入的是 .../VOCdevkit，则其父目录通常是 VOC/images，移动后的图片在这里
    for base in (voc_root, voc_root.parent):
        moved = base / f"{split}{year}"
        if moved.exists():
            voc_img_dirs.append(moved)

    for stem in img_ids:
        xml_path = ann_dir / f"{stem}.xml"
        src_img_path = _find_image_by_stem_in_dirs(voc_img_dirs, stem)
        if not xml_path.exists() or src_img_path is None:
            skipped_missing += 1
            continue

        parsed = _parse_voc_xml(xml_path)
        width = int(parsed["width"])
        height = int(parsed["height"])
        if width <= 0 or height <= 0:
            try:
                width, height = _get_image_size_from_file(src_img_path)
            except Exception:
                skipped_missing += 1
                continue

        objects = parsed["objects"]
        has_replaced = any(o["name"] == voc_class_to_replace for o in objects)
        if has_replaced and drop_voc_images_with_replaced_class:
            skipped_has_replaced += 1
            continue

        kept_anns: list[dict[str, Any]] = []
        for obj in objects:
            name = obj["name"]
            if name == voc_class_to_replace:
                continue
            if skip_voc_difficult and int(obj.get("difficult", 0)) == 1:
                continue
            if name not in voc_name_to_id:
                continue
            xmin, ymin, xmax, ymax = obj["bbox_voc"]
            xywh = _voc_bbox_to_coco_xywh(
                xmin=float(xmin),
                ymin=float(ymin),
                xmax=float(xmax),
                ymax=float(ymax),
                img_w=width,
                img_h=height,
            )
            if xywh is None:
                skipped_bad_bbox += 1
                continue
            x, y, w, h = xywh
            kept_anns.append(
                {
                    "category_id": int(voc_name_to_id[name]),
                    "bbox": [x, y, w, h],
                    "area": float(w * h),
                    "segmentation": [],
                    "iscrowd": 0,
                }
            )

        if not kept_anns and has_replaced:
            skipped_only_replaced += 1
            continue

        dest_name = f"{voc_file_prefix}{src_img_path.name}"
        dest_img_path = output_img_dir / dest_name
        if copy_images:
            if overwrite_images or not dest_img_path.exists():
                shutil.copy2(src_img_path, dest_img_path)

        mixed_coco["images"].append(
            {
                "id": img_id_counter,
                "width": width,
                "height": height,
                "file_name": dest_name,
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": "",
            }
        )

        for ann in kept_anns:
            mixed_coco["annotations"].append(
                {
                    "id": ann_id_counter,
                    "image_id": img_id_counter,
                    "category_id": ann["category_id"],
                    "bbox": ann["bbox"],
                    "area": ann["area"],
                    "segmentation": ann["segmentation"],
                    "iscrowd": ann["iscrowd"],
                }
            )
            ann_id_counter += 1

        img_id_counter += 1

    # 添加 COCO 数据：调整 ID，category_id 改为替换的 VOC 类 ID
    img_id_map: dict[int, int] = {}  # COCO 原 img_id -> 新 img_id
    skipped_coco_missing_img = 0
    for coco_img in coco_imgs:
        coco_img_id = int(coco_img.get("id"))
        src_img_path = coco_img_dir / str(coco_img.get("file_name"))
        dest_name = f"{coco_file_prefix}{src_img_path.name}"
        dest_img_path = output_img_dir / dest_name

        if not src_img_path.exists():
            skipped_coco_missing_img += 1
            continue
        if copy_images:
            if overwrite_images or not dest_img_path.exists():
                shutil.copy2(src_img_path, dest_img_path)

        new_img_id = img_id_counter
        img_id_map[coco_img_id] = new_img_id
        img_id_counter += 1

        width = int(coco_img.get("width") or 0)
        height = int(coco_img.get("height") or 0)
        if width <= 0 or height <= 0:
            width, height = _get_image_size_from_file(dest_img_path if dest_img_path.exists() else src_img_path)

        mixed_coco["images"].append(
            {
                "id": new_img_id,
                "width": width,
                "height": height,
                "file_name": dest_name,
                "license": int(coco_img.get("license") or 0),
                "flickr_url": coco_img.get("flickr_url", ""),
                "coco_url": coco_img.get("coco_url", ""),
                "date_captured": coco_img.get("date_captured", ""),
            }
        )

    for coco_img_id, anns in coco_anns_by_img.items():
        new_img_id = img_id_map.get(int(coco_img_id))
        if new_img_id is None:
            continue
        for coco_ann in anns:
            out_cat_id = coco_catid_to_out_catid[int(coco_ann.get("category_id"))]
            bbox = coco_ann.get("bbox", [0, 0, 0, 0])
            area = coco_ann.get("area")
            if area is None:
                try:
                    area = float(bbox[2]) * float(bbox[3])
                except Exception:
                    area = 0.0
            mixed_coco["annotations"].append(
                {
                    "id": ann_id_counter,
                    "image_id": new_img_id,
                    "category_id": int(out_cat_id),
                    "bbox": bbox,
                    "area": area,
                    "segmentation": coco_ann.get("segmentation", []),
                    "iscrowd": int(coco_ann.get("iscrowd", 0)),
                }
            )
            ann_id_counter += 1

    # 保存 JSON
    _validate_coco(mixed_coco)
    _save_json(output_json, mixed_coco)

    print(
        "转换完成："
        f'{len(mixed_coco["images"])} 张图像，{len(mixed_coco["annotations"])} 个注解。'
        f" (VOC 缺失跳过 {skipped_missing}, 仅含被替换类跳过 {skipped_only_replaced}, "
        f"含被替换类整图跳过 {skipped_has_replaced}, VOC 坏框跳过 {skipped_bad_bbox}, "
        f"COCO 缺图跳过 {skipped_coco_missing_img})"
    )
    return mixed_coco


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Replace one VOC class with a COCO class and export COCO-format JSON.")
    p.add_argument("--voc-root", required=True, help="VOCdevkit root (contains VOC{year}/Annotations etc.)")
    p.add_argument("--voc-year", required=True, help="VOC year, e.g. 2012")
    p.add_argument("--voc-split", required=True, help="VOC split file name, e.g. train/val/trainval")
    p.add_argument("--coco-ann", required=True, help="COCO instances JSON path")
    p.add_argument("--coco-img-dir", required=True, help="COCO images directory (contains image files referenced in JSON)")
    p.add_argument("--output-json", required=True, help="Output COCO JSON path")
    p.add_argument("--output-img-dir", required=True, help="Output images directory (VOC+COCO images will be copied here)")
    p.add_argument("--voc-class", default="aeroplane", help="VOC class name to replace, default: aeroplane")
    p.add_argument("--coco-class", default="orange", help="COCO class name to use, default: orange")
    p.add_argument("--limit-coco-images", type=int, default=None, help="Limit number of selected COCO images")
    p.add_argument("--coco-sample-seed", type=int, default=None, help="Shuffle+sample COCO images deterministically")
    p.add_argument("--keep-voc-difficult", action="store_true", help="Keep VOC difficult=1 objects (default skips)")
    p.add_argument(
        "--drop-voc-images-with-replaced-class",
        action="store_true",
        help="Drop any VOC image that contains the replaced class (avoids unlabeled objects).",
    )
    p.add_argument(
        "--no-map-coco-other-categories",
        action="store_true",
        help="Only import COCO annotations of --coco-class (default maps other VOC-overlapping categories too).",
    )
    p.add_argument("--voc-prefix", default="", help="Prefix for copied VOC image filenames in output folder")
    p.add_argument("--coco-prefix", default="", help="Prefix for copied COCO image filenames in output folder")
    p.add_argument("--overwrite-images", action="store_true", help="Overwrite images in output folder if already exist")
    p.add_argument("--no-copy-images", action="store_true", help="Do not copy images (only write JSON)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    voc_with_coco_replace_to_coco(
        voc_root=args.voc_root,
        year=args.voc_year,
        split=args.voc_split,
        coco_ann_json=args.coco_ann,
        coco_img_dir=args.coco_img_dir,
        output_json=args.output_json,
        output_img_dir=args.output_img_dir,
        voc_class_to_replace=args.voc_class,
        coco_class_to_use=args.coco_class,
        limit_coco_imgs=args.limit_coco_images,
        coco_sample_seed=args.coco_sample_seed,
        skip_voc_difficult=not args.keep_voc_difficult,
        drop_voc_images_with_replaced_class=args.drop_voc_images_with_replaced_class,
        include_mapped_coco_categories=not args.no_map_coco_other_categories,
        voc_file_prefix=args.voc_prefix,
        coco_file_prefix=args.coco_prefix,
        overwrite_images=args.overwrite_images,
        copy_images=not args.no_copy_images,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
