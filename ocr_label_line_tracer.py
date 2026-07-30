import fitz
import math
import io
import pytesseract
import logging
from pytesseract import Output
from PIL import Image
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Set

@dataclass
class Config:
    zoom: float = 3.0
    psm_mode: str = '--psm 11'
    radius_limit: float = 50.0
    length_multiplier: float = 3.0
    min_line_len: float = 2.0
    max_segments: int = 2
    target_keywords: List[str] = field(default_factory=lambda: ["gas meter", "electric meter", "water meter", "hydro meter"])
    page_numbers: List[int] = field(default_factory=lambda: [0])
    export_debug_image: bool = True
    debug_image_prefix: str = "output_traced"

@dataclass
class Point:
    x: float
    y: float

@dataclass
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

@dataclass
class TargetNode:
    text: str
    rect: fitz.Rect

@dataclass
class TraceResult:
    target_text: str
    bbox: BoundingBox
    terminal_point: Optional[Point]
    is_successful: bool
    traced_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]]

class GeometryEngine:
    @staticmethod
    def calc_dist_rect_point(rect: fitz.Rect, pt: Tuple[float, float]) -> float:
        dx = max(0, max(rect.x0 - pt[0], pt[0] - rect.x1))
        dy = max(0, max(rect.y0 - pt[1], pt[1] - rect.y1))
        return math.hypot(dx, dy)

    @staticmethod
    def calc_dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    @staticmethod
    def calc_path_length(path_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]]) -> float:
        total_len = 0.0
        for p1, p2 in path_segments:
            total_len += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        return total_len

    @staticmethod
    def build_spatial_hash(lines: List[Tuple[Tuple[float, float], Tuple[float, float]]], tolerance: int = 1) -> Dict[Tuple[float, float], List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
        logging.debug(f"Building spatial hash for {len(lines)} lines with tolerance {tolerance}")
        spatial_hash: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
        for l1, l2 in lines:
            k1 = (round(l1[0], tolerance), round(l1[1], tolerance))
            k2 = (round(l2[0], tolerance), round(l2[1], tolerance))
            if k1 not in spatial_hash:
                spatial_hash[k1] = []
            if k2 not in spatial_hash:
                spatial_hash[k2] = []
            spatial_hash[k1].append((l1, l2))
            spatial_hash[k2].append((l1, l2))
        return spatial_hash

    @classmethod
    def trace_line(cls, start_line: Tuple[Tuple[float, float], Tuple[float, float]], spatial_hash: Dict, max_segments: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        if not start_line:
            return []
        
        traced: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = {start_line}
        to_check = [start_line]

        while to_check:
            if len(traced) > max_segments:
                logging.debug(f"Max segments {max_segments} reached, aborting trace")
                return []
            
            current = to_check.pop(0)
            cp1, cp2 = current
            k1 = (round(cp1[0], 1), round(cp1[1], 1))
            k2 = (round(cp2[0], 1), round(cp2[1], 1))
            
            neighbors = spatial_hash.get(k1, []) + spatial_hash.get(k2, [])
            
            for l1, l2 in neighbors:
                line = (l1, l2)
                rev_line = (l2, l1)
                
                if line in traced or rev_line in traced:
                    continue
                    
                if (cls.calc_dist(cp1, l1) < 0.1 or cls.calc_dist(cp1, l2) < 0.1 or
                    cls.calc_dist(cp2, l1) < 0.1 or cls.calc_dist(cp2, l2) < 0.1):
                    traced.add(line)
                    to_check.append(line)
                    
        return list(traced)

    @classmethod
    def get_closest_line(cls, rect_anchor: fitz.Rect, all_lines: List, spatial_hash: Dict, config: Config) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        candidates = []
        for p1, p2 in all_lines:
            if cls.calc_dist(p1, p2) < config.min_line_len:
                continue
                
            d1 = cls.calc_dist_rect_point(rect_anchor, p1)
            d2 = cls.calc_dist_rect_point(rect_anchor, p2)
            min_d = min(d1, d2)
            
            if min_d <= config.radius_limit:
                candidates.append((min_d, (p1, p2)))
                
        candidates.sort(key=lambda x: x[0])
        logging.debug(f"Found {len(candidates)} line candidates within radius {config.radius_limit}")
        
        font_size_proxy = min(rect_anchor.width, rect_anchor.height)
        min_path_length = font_size_proxy * config.length_multiplier
        
        for dist, line in candidates:
            traced_path = cls.trace_line(line, spatial_hash, max_segments=config.max_segments)
            path_length = cls.calc_path_length(traced_path)
            logging.debug(f"Evaluating candidate dist: {dist:.2f}, path_len: {path_length:.2f} (min required: {min_path_length:.2f})")
            if path_length >= min_path_length:
                return line
        return None

    @classmethod
    def get_terminal_point(cls, traced_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]], anchor_rect: fitz.Rect) -> Optional[Point]:
        if not traced_segments:
            return None
            
        endpoints = []
        for p1, p2 in traced_segments:
            endpoints.extend([p1, p2])
            
        furthest_pt = None
        max_dist = -1.0
        
        for pt in endpoints:
            dist = cls.calc_dist_rect_point(anchor_rect, pt)
            if dist > max_dist:
                max_dist = dist
                furthest_pt = pt
                
        if furthest_pt:
            return Point(x=furthest_pt[0], y=furthest_pt[1])
        return None

class TextExtractor:
    def __init__(self, config: Config):
        self.config = config

    def extract_targets(self, page: fitz.Page, img: Image.Image) -> List[TargetNode]:
        all_groups = {}
        orig_W, orig_H = img.size
        passes = [(0, None), (90, Image.Transpose.ROTATE_90), (270, Image.Transpose.ROTATE_270)]
        
        for angle, transpose_method in passes:
            logging.debug(f"Executing OCR pass at angle {angle}")
            current_img = img.transpose(transpose_method) if transpose_method else img
            try:
                ocr_data = pytesseract.image_to_data(current_img, output_type=Output.DICT, config=self.config.psm_mode)
            except Exception as e:
                logging.error(f"OCR pass {angle} failed: {e}")
                continue
                
            n_boxes = len(ocr_data['text'])
            for i in range(n_boxes):
                word = str(ocr_data['text'][i]).strip().lower()
                if not word:
                    continue
                    
                block_id = ocr_data['block_num'][i]
                line_id = ocr_data['line_num'][i]
                key = f"ang{angle}_b{block_id}_l{line_id}"
                
                x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
                
                if angle == 0:
                    x_orig, y_orig, w_orig, h_orig = x, y, w, h
                elif angle == 90:
                    x_orig, y_orig, w_orig, h_orig = orig_W - y - h, x, h, w
                elif angle == 270:
                    x_orig, y_orig, w_orig, h_orig = y, orig_H - x - w, h, w
                    
                if key not in all_groups:
                    all_groups[key] = {
                        'text': [word],
                        'x0': x_orig, 'y0': y_orig,
                        'x1': x_orig + w_orig, 'y1': y_orig + h_orig
                    }
                else:
                    all_groups[key]['text'].append(word)
                    all_groups[key]['x0'] = min(all_groups[key]['x0'], x_orig)
                    all_groups[key]['y0'] = min(all_groups[key]['y0'], y_orig)
                    all_groups[key]['x1'] = max(all_groups[key]['x1'], x_orig + w_orig)
                    all_groups[key]['y1'] = max(all_groups[key]['y1'], y_orig + h_orig)
                    
        targets = []
        for key, data in all_groups.items():
            full_text = " ".join(data['text'])
            is_match = any(all(word in full_text for word in kw.split()) for kw in self.config.target_keywords)
            
            if is_match:
                logging.debug(f"Target match found: '{full_text}'")
                x0_pt, y0_pt = data['x0'] / self.config.zoom, data['y0'] / self.config.zoom
                x1_pt, y1_pt = data['x1'] / self.config.zoom, data['y1'] / self.config.zoom
                
                rect_rotated = fitz.Rect(
                    x0_pt + page.rect.x0, y0_pt + page.rect.y0,
                    x1_pt + page.rect.x0, y1_pt + page.rect.y0
                )
                inst = rect_rotated * page.derotation_matrix
                targets.append(TargetNode(text=full_text, rect=inst))
                
        return targets

class PDFProcessor:
    @staticmethod
    def load_document(pdf_path: str) -> fitz.Document:
        try:
            doc = fitz.open(pdf_path)
            repaired_bytes = doc.tobytes(clean=True)
            return fitz.open("stream", repaired_bytes)
        except Exception as e:
            logging.warning(f"Clean load failed, attempting standard load: {e}")
            return fitz.open(pdf_path)

    @staticmethod
    def get_pixmap_image(page: fitz.Page, zoom: float) -> Image.Image:
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        return Image.open(io.BytesIO(pix.tobytes("png")))

    @staticmethod
    def extract_lines(page: fitz.Page) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        lines = []
        paths = page.get_drawings()
        for path in paths:
            for item in path["items"]:
                if item[0] == "l":
                    lines.append(((item[1].x, item[1].y), (item[2].x, item[2].y)))
        return lines

class SiteMapAnalyzer:
    def __init__(self, config: Config):
        self.config = config
        self.text_extractor = TextExtractor(config)
        self.geo_engine = GeometryEngine()

    def process_page(self, doc: fitz.Document, page_num: int) -> List[TraceResult]:
        page = doc[page_num]
        img = PDFProcessor.get_pixmap_image(page, self.config.zoom)
        targets = self.text_extractor.extract_targets(page, img)
        logging.debug(f"Total targets extracted on page {page_num}: {len(targets)}")
        
        lines = PDFProcessor.extract_lines(page)
        logging.debug(f"Total vector lines extracted: {len(lines)}")
        spatial_hash = self.geo_engine.build_spatial_hash(lines)
        
        results = []
        for target in targets:
            logging.debug(f"Processing tracing for target: {target.text}")
            closest_line = self.geo_engine.get_closest_line(target.rect, lines, spatial_hash, self.config)
            if closest_line:
                traced_segments = self.geo_engine.trace_line(closest_line, spatial_hash, self.config.max_segments)
                terminal_pt = self.geo_engine.get_terminal_point(traced_segments, target.rect)
                
                bbox = BoundingBox(x0=target.rect.x0, y0=target.rect.y0, x1=target.rect.x1, y1=target.rect.y1)
                results.append(TraceResult(
                    target_text=target.text,
                    bbox=bbox,
                    terminal_point=terminal_pt,
                    is_successful=True,
                    traced_segments=traced_segments
                ))
            else:
                logging.debug(f"Failed to find valid leader line for {target.text}")
                bbox = BoundingBox(x0=target.rect.x0, y0=target.rect.y0, x1=target.rect.x1, y1=target.rect.y1)
                results.append(TraceResult(
                    target_text=target.text,
                    bbox=bbox,
                    terminal_point=None,
                    is_successful=False,
                    traced_segments=[]
                ))
                
        if self.config.export_debug_image:
            self._export_debug_image(page, results, page_num)
            
        return results

    def _export_debug_image(self, page: fitz.Page, results: List[TraceResult], page_num: int):
        for res in results:
            rect = fitz.Rect(res.bbox.x0, res.bbox.y0, res.bbox.x1, res.bbox.y1)
            page.draw_rect(rect, color=(1, 0, 0), width=1.5)
            if res.is_successful:
                for p1, p2 in res.traced_segments:
                    page.draw_line(p1, p2, color=(0, 0, 1), width=2.0)
        
        out_path = f"{self.config.debug_image_prefix}_page_{page_num}.png"
        pix_final = page.get_pixmap(dpi=300)
        img_final = Image.open(io.BytesIO(pix_final.tobytes("png")))
        img_final.save(out_path)
        logging.info(f"Debug image saved to {out_path}")