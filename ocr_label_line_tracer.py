import fitz
import math
import io
import pytesseract
import argparse
from pytesseract import Output
from PIL import Image

def calc_dist_rect_point(rect, pt):
    dx = max(0, max(rect.x0 - pt[0], pt[0] - rect.x1))
    dy = max(0, max(rect.y0 - pt[1], pt[1] - rect.y1))
    return math.hypot(dx, dy)

def calc_dist(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def calc_path_length(path_segments):
    total_len = 0.0
    for p1, p2 in path_segments:
        total_len += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return total_len

def build_spatial_hash(lines, tolerance=1):
    spatial_hash = {}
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

def trace_line(start_line, spatial_hash, max_segments=3):
    if not start_line:
        return []

    traced = {start_line}
    to_check = [start_line]

    while to_check:
        if len(traced) > max_segments:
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

            if (calc_dist(cp1, l1) < 0.1 or calc_dist(cp1, l2) < 0.1 or
                calc_dist(cp2, l1) < 0.1 or calc_dist(cp2, l2) < 0.1):
                traced.add(line)
                to_check.append(line)

    return list(traced)

def get_closest_line(rect_anchor, all_lines, spatial_hash, rad_limit, length_multiplier=3.0, min_len=2.0):
    candidates = []
    for p1, p2 in all_lines:
        if calc_dist(p1, p2) < min_len:
            continue

        d1 = calc_dist_rect_point(rect_anchor, p1)
        d2 = calc_dist_rect_point(rect_anchor, p2)
        min_d = min(d1, d2)

        if min_d <= rad_limit:
            candidates.append((min_d, (p1, p2)))

    candidates.sort(key=lambda x: x[0])

    font_size_proxy = min(rect_anchor.width, rect_anchor.height)
    min_path_length = font_size_proxy * length_multiplier
    print(f"      -> Anchor font proxy: {font_size_proxy:.2f} pts | Required path length threshold: {min_path_length:.2f} pts")

    rejected_count = 0
    for dist, line in candidates:
        traced_path = trace_line(line, spatial_hash, max_segments=2)
        path_length = calc_path_length(traced_path)

        if path_length >= min_path_length:
            if rejected_count > 0:
                print(f"      -> Ignored {rejected_count} short segment(s) (likely SHX vectors).")
            print(f"      -> Accepted candidate at distance {dist:.2f} pts with total path length {path_length:.2f} pts")
            return line
        else:
            rejected_count += 1

    if rejected_count > 0:
        print(f"      -> Rejected all {rejected_count} candidates for failing minimum path length.")
    return None

def get_repaired_doc(pdf_path):
    print(f"[STEP 1] Loading and cleaning PDF: {pdf_path}")
    original_doc = fitz.open(pdf_path)
    repaired_bytes = original_doc.tobytes(clean=True)
    return fitz.open("stream", repaired_bytes)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_filename")
    parser.add_argument("--output", default="output_traced.png")
    args = parser.parse_args()

    page_num = 0
    radius_limit = 150.0
    
    print("="*60)
    print(" SITE MAP UTILITY TRACING PIPELINE INITIALIZED")
    print("="*60)

    try:
        doc = get_repaired_doc(args.pdf_filename)
    except Exception as e:
        print(f"[WARN] Clean load failed: {e}. Falling back to standard load.")
        try:
            doc = fitz.open(args.pdf_filename)
        except Exception as e2:
            print(f"[FATAL ERROR] Could not open PDF: {e2}")
            return
        
    try:
        page = doc[page_num]
        print(f"[STEP 2] Page {page_num} successfully accessed.")
    except Exception as e:
        print(f"[FATAL ERROR] Could not access page: {e}")
        return

    print("[STEP 3] Generating scaled pixmap for OCR processing...")
    try:
        zoom = 3.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        orig_W, orig_H = img.size
        print(f"      -> Pixmap generated. Internal render size: {orig_W}x{orig_H}")
    except Exception as e:
        print(f"[FATAL ERROR] Could not generate pixmap: {e}")
        return

    custom_config = r'--psm 11'
    all_groups = {}
    passes = [(0, None), (90, Image.Transpose.ROTATE_90), (270, Image.Transpose.ROTATE_270)]

    print("[STEP 4] Executing multi-pass OCR for SHX vector font detection...")
    for angle, transpose_method in passes:
        if transpose_method:
            current_img = img.transpose(transpose_method)
        else:
            current_img = img

        try:
            ocr_data = pytesseract.image_to_data(current_img, output_type=Output.DICT, config=custom_config)
            n_boxes = len(ocr_data['text'])
            print(f"      -> Pass {angle}° complete. Discovered {n_boxes} potential text blocks.")
        except Exception as e:
            print(f"      -> [ERROR] OCR pass {angle}° failed: {e}")
            continue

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

    merged_instances = []
    print("[STEP 5] Filtering aggregate OCR results for POI keywords...")
    for key, data in all_groups.items():
        full_text = " ".join(data['text'])

        if (("gas" in full_text and "meter" in full_text) or
            ("electric" in full_text and "meter" in full_text) or
            ("water" in full_text and "meter" in full_text) or
            ("hydro" in full_text and "meter" in full_text)):

            x0_pt, y0_pt = data['x0'] / zoom, data['y0'] / zoom
            x1_pt, y1_pt = data['x1'] / zoom, data['y1'] / zoom

            rect_rotated = fitz.Rect(
                x0_pt + page.rect.x0, y0_pt + page.rect.y0,
                x1_pt + page.rect.x0, y1_pt + page.rect.y0
            )

            inst = rect_rotated * page.derotation_matrix
            merged_instances.append(inst)
            print(f"      -> Valid anchor located: '{full_text}'")
    
    print(f"      -> Total target anchors established: {len(merged_instances)}")

    print("[STEP 6] Extracting raw vector geometry from CAD PDF...")
    try:
        paths = page.get_drawings()
        print(f"      -> Extraction successful: {len(paths)} distinct drawing paths found.")
    except Exception as e:
        print(f"[FATAL ERROR] Vector extraction failed: {e}")
        return
        
    lines = []
    for path in paths:
        for item in path["items"]:
            if item[0] == "l":
                lines.append(((item[1].x, item[1].y), (item[2].x, item[2].y)))
    
    print(f"      -> Flattened to {len(lines)} continuous line segments.")

    print("[STEP 7] Constructing spatial hash map (Adjacency List) for O(1) lookups...")
    spatial_hash = build_spatial_hash(lines)

    print("[STEP 8] Executing geometric line tracing against anchors...")
    try:
        for index, inst in enumerate(merged_instances, 1):
            print(f"\n   [Anchor {index} Processing]")
            page.draw_rect(inst, color=(1, 0, 0), width=1.5)

            closest_line = get_closest_line(inst, lines, spatial_hash, radius_limit)
            if closest_line:
                connected_lines = trace_line(closest_line, spatial_hash)
                print(f"      -> Trace complete. Total connecting segments traversed: {len(connected_lines)}")
                for p1, p2 in connected_lines:
                    page.draw_line(p1, p2, color=(0, 0, 1), width=2.0)
            else:
                print("      -> Trace aborted. No valid leader line met criteria within radius.")

        print(f"\n[STEP 9] Rendering final output image to: {args.output}")
        pix_final = page.get_pixmap(dpi=300)
        img_final = Image.open(io.BytesIO(pix_final.tobytes("png")))
        img_final.save(args.output)
        print("="*60)
        print(" PIPELINE EXECUTION COMPLETE")
        print("="*60)
        
    except Exception as e:
        print(f"[FATAL ERROR] Failure during final tracing/rendering: {e}")

if __name__ == "__main__":
    main()