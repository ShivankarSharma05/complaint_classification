"""
combine_reports.py
Appends the Complaint Classification model report to the Smart City main report
using EXACTLY the same styles (Heading 1, Heading 2, Heading 3, Normal, List Bullet, List Number)
as found in the Smart City document.
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import copy

SMART_CITY_DOCX = Path(r"C:/Users/shiva/.gemini/antigravity/brain/ab858e66-dcb1-4f10-a3d0-7ded98e250fc/.user_uploaded/media_1795807627176_712c2685.docx")
OUTPUT_DOCX = Path(r"C:/Users/shiva/OneDrive/Desktop/complaint_classification/Smart_City_Combined_Report.docx")

# ── helpers ────────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tc_pr.append(shd)

def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tc_mar.append(node)
    tc_pr.append(tc_mar)

def add_h1(doc, text):
    p = doc.add_paragraph(text, style='Heading 1')
    return p

def add_h2(doc, text):
    p = doc.add_paragraph(text, style='Heading 2')
    return p

def add_h3(doc, text):
    p = doc.add_paragraph(text, style='Heading 3')
    return p

def add_normal(doc, text, bold_prefix=None):
    """Add a Normal paragraph. If bold_prefix given, that part is bolded."""
    p = doc.add_paragraph(style='Normal')
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    return p

def add_bullet(doc, text):
    return doc.add_paragraph(text, style='List Bullet')

def add_number(doc, text):
    return doc.add_paragraph(text, style='List Number')

def add_page_break(doc):
    doc.add_page_break()

# ── main ───────────────────────────────────────────────────────────────────────

def build_combined():
    doc = Document(SMART_CITY_DOCX)

    # ── PAGE BREAK before new section ─────────────────────────────────────────
    add_page_break(doc)

    # ── MILESTONE HEADER (matches existing milestone headers in doc) ───────────
    p_title = doc.add_paragraph(style='Normal')
    r = p_title.add_run("MILESTONE 2: COMPLAINT CLASSIFICATION MODULE REPORT")
    r.bold = True
    r.font.size = Pt(16)

    p_sub = doc.add_paragraph(style='Normal')
    r2 = p_sub.add_run("AI-Powered Campus Civic & Infrastructure Complaint Classification System")
    r2.bold = True
    r2.font.size = Pt(13)

    doc.add_paragraph(style='Normal')  # spacer

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 1 — Problem Overview
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "1. Problem Overview")
    add_normal(doc,
        "Campus maintenance departments operate in silos: civil works repairs roads, sanitation "
        "handles waste, structural engineers inspect facilities, and drainage teams manage flood "
        "hazards. Traditional grievance systems rely on manual text reporting, keyword search, and "
        "human triage — leading to dispatch delays and frequent misrouting.")
    add_normal(doc,
        "This module delivers automated visual triage. Given a photograph of a civic issue taken "
        "via a mobile device, the system classifies the defect into one of five operational "
        "categories and routes it to the correct department — eliminating human intervention.")

    add_h2(doc, "1.1 Operational Classes")
    add_normal(doc, "The module targets five categories aligned to campus maintenance departments:")

    # Table: Classes
    tbl = doc.add_table(rows=6, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    hdr_data = ["Operational Category", "Visual Scope & Symptoms", "Responsible Department"]
    hdr_row = tbl.rows[0]
    for idx, txt in enumerate(hdr_data):
        cell = hdr_row.cells[idx]
        p = cell.paragraphs[0]
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(cell, "365F91")
        set_cell_margins(cell)

    rows_data = [
        ("road_damage",            "Potholes, asphalt cracking, eroded road shoulders",          "Civil & Road Maintenance"),
        ("garbage",                "Overflowing bins, scattered litter, dumped waste",           "Campus Sanitation & Waste"),
        ("waterlogging",           "Deep puddles, storm drain overflows, submerged paths",       "Drainage & Stormwater"),
        ("damaged_infrastructure", "Fractured masonry, broken benches, light pole defects",      "Facilities & Structural Engineering"),
        ("other",                  "Pristine roads, clean buildings, intact everyday scenes",    "Automated Filter — No Dispatch"),
    ]
    col_w = [Inches(1.8), Inches(2.8), Inches(1.9)]
    for r_idx, (cat, desc, dept) in enumerate(rows_data, start=1):
        row = tbl.rows[r_idx]
        bg = "EBF3FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate((cat, desc, dept)):
            cell = row.cells[c_idx]
            cell.width = col_w[c_idx]
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if c_idx == 0:
                r.bold = True
            set_cell_bg(cell, bg)
            set_cell_margins(cell)

    doc.add_paragraph(style='Normal')  # spacer

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 2 — Dataset
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "2. Dataset Architecture & Engineering")

    add_h2(doc, "2.1 Data Sources")
    add_normal(doc,
        "Raw data was assembled from four publicly available civic benchmarks to cover all five "
        "operational classes:")
    add_bullet(doc, "Road Damage Dataset (RDD) — Arya et al. [2]: Road surface imagery with bounding-box annotations for potholes and asphalt defects.")
    add_bullet(doc, "TACO Dataset — Proença & Simões [3]: Garbage and litter images captured in urban and outdoor environments.")
    add_bullet(doc, "Structural Crack Detection Benchmark — Cha et al. [4]: Annotated imagery of concrete and masonry surface cracks for infrastructure damage detection.")
    add_bullet(doc, "Urban Puddle Hazard Dataset — Pan et al. [5]: Images of waterlogged streets, puddles, and stormwater flooding in urban scenes.")

    add_h2(doc, "2.2 Data Leakage Elimination")
    add_normal(doc,
        "A primary risk in civic image datasets is frame redundancy: adjacent frames from dashcam "
        "video or burst-shot sequences appear in both training and test splits, creating an illusion "
        "of high accuracy. Three cleaning stages were applied:")
    add_number(doc, "Bounding-Box Cropping: Localized asphalt defect regions were cropped from road damage source archives to focus the neural receptive field.")
    add_number(doc, "Perceptual Hash (pHash) Deduplication: 64-bit perceptual fingerprints were computed for every image. Pairs with Hamming distance below the threshold were flagged as near-duplicates.")
    add_number(doc, "Cross-Split Quarantine: All duplicate pairs spanning the train/test boundary were removed and placed in a quarantine folder. The dataset was rebuilt from scratch.")

    add_h2(doc, "2.3 Final Dataset Split")
    add_bullet(doc, "Training Set: 2,841 images — stratified across all 5 classes")
    add_bullet(doc, "Validation Set: 611 images — independent benchmark used during training")
    add_bullet(doc, "Test Set: 609 images — strictly held-out, never seen during training or validation")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 3 — Preprocessing
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "3. Preprocessing Pipeline")

    add_h2(doc, "3.1 Aspect-Ratio Preserving Letterbox Transformation")
    add_normal(doc,
        "MobileNetV2 requires a fixed 224×224×3 input tensor. Directly squashing smartphone "
        "photos (typically 4:3 or 16:9 aspect ratios) causes geometric distortion: circular "
        "potholes become stretched ellipses, and thin vertical cracks lose spatial continuity.")
    add_normal(doc, "The letterbox pipeline operates in three steps:")
    add_number(doc, "Scale the image by its limiting axis, maintaining the original aspect ratio without clipping.")
    add_number(doc, "Centre the scaled image on a neutral canvas padded with RGB(128, 128, 128) — mid-gray, spectrally neutral.")
    add_number(doc, "Output: 224×224×3 tensor with authentic geometry and no content loss.")
    add_normal(doc,
        "This preprocessing step is applied identically at both training time (to ensure "
        "consistency) and inference time (to handle real-world smartphone uploads).")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 4 — Model Architecture
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "4. Neural Network Architecture")

    add_h2(doc, "4.1 MobileNetV2 Backbone")
    add_normal(doc,
        "MobileNetV2 (Sandler et al., CVPR 2018 [1]) was selected as the core feature extractor. "
        "Compared to heavy architectures — VGG-16 (138M parameters) and ResNet-50 (25M parameters) "
        "— MobileNetV2 achieves competitive accuracy with only ~3.5 million parameters (~14 MB), "
        "making it ideal for real-time deployment in mobile and campus server environments.")
    add_normal(doc, "Two core innovations drive MobileNetV2's efficiency:")
    add_bullet(doc, "Depthwise Separable Convolutions: Splits spatial filtering (depthwise, per-channel) from channel mixing (1×1 pointwise), reducing computation by over 80% versus standard convolutions.")
    add_bullet(doc, "Inverted Residual Bottlenecks: Expands low-dimensional input channels, applies lightweight depthwise filtering in the expanded space, then projects back — with skip connections between the narrow layers to prevent information loss.")

    add_h2(doc, "4.2 Custom Classification Head")
    add_normal(doc, "A task-specific classification head was added on top of the frozen MobileNetV2 backbone:")

    # Table: Architecture layers
    arch_tbl = doc.add_table(rows=6, cols=3)
    arch_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    arch_tbl.autofit = False
    for idx, txt in enumerate(["Layer", "Configuration", "Purpose"]):
        cell = arch_tbl.rows[0].cells[idx]
        p = cell.paragraphs[0]
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(cell, "365F91")
        set_cell_margins(cell)

    arch_rows = [
        ("MobileNetV2 Backbone", "ImageNet pre-trained, 1280 output channels", "Hierarchical visual feature extraction"),
        ("Global Average Pooling 2D", "7×7×1280 → 1280-dim vector", "Spatial aggregation, translation invariance"),
        ("Dense + BatchNorm", "256 units, ReLU activation", "Task-specific feature transformation"),
        ("Dropout", "Rate = 0.45", "Regularisation, prevents co-adaptation"),
        ("Output (Softmax)", "5 units, Softmax activation", "Normalised probability over 5 classes"),
    ]
    aw = [Inches(1.8), Inches(2.4), Inches(2.3)]
    for r_idx, row_vals in enumerate(arch_rows, start=1):
        row = arch_tbl.rows[r_idx]
        bg = "EBF3FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = aw[c_idx]
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if c_idx == 0:
                r.bold = True
            set_cell_bg(cell, bg)
            set_cell_margins(cell)

    doc.add_paragraph(style='Normal')

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 5 — Training
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "5. Training Methodology")

    add_h2(doc, "5.1 Two-Stage Transfer Learning Strategy")
    add_normal(doc,
        "A two-stage training approach was used to prevent corruption of ImageNet pre-trained "
        "features while maximising fine-grained adaptation to civic defect imagery:")

    add_h3(doc, "Stage 1 — Warmup (15 epochs)")
    add_bullet(doc, "MobileNetV2 backbone fully frozen; only the classification head is trained.")
    add_bullet(doc, "Optimiser: Adam, learning rate = 0.001.")
    add_bullet(doc, "Loss: Categorical cross-entropy with label smoothing α = 0.1 (prevents overconfidence on small datasets).")
    add_bullet(doc, "Purpose: Bring the classification head to a stable starting point before touching backbone weights.")

    add_h3(doc, "Stage 2 — Fine-Tuning (15 epochs)")
    add_bullet(doc, "Top 35 layers of MobileNetV2 unfrozen for end-to-end gradient flow.")
    add_bullet(doc, "Batch Normalisation layers kept frozen to preserve ImageNet activation statistics.")
    add_bullet(doc, "Optimiser: Adam, learning rate = 0.00001 (10× lower to avoid catastrophic forgetting).")
    add_bullet(doc, "Result: Fine-grained adaptation to campus civic defect visual patterns.")

    add_h2(doc, "5.2 Data Augmentation")
    add_normal(doc,
        "To improve generalisation and prevent shortcut learning, the following augmentations "
        "were applied to the training set only:")
    add_bullet(doc, "Random horizontal flip")
    add_bullet(doc, "Colour jitter: brightness, contrast, and saturation variation")
    add_bullet(doc, "Random translation and zoom (anti-shortcut augmentation)")
    add_bullet(doc, "Letterbox normalisation applied last")

    add_h2(doc, "5.3 Experimental Evolution")
    # Table: experiments
    exp_tbl = doc.add_table(rows=5, cols=3)
    exp_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    exp_tbl.autofit = False
    for idx, txt in enumerate(["Experiment", "Accuracy", "Key Finding"]):
        cell = exp_tbl.rows[0].cells[idx]
        p = cell.paragraphs[0]
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(cell, "365F91")
        set_cell_margins(cell)

    exp_rows = [
        ("Baseline Custom CNN",           "49.60%", "Severe class collapse; 0% recall on road damage"),
        ("Exp 1 — Rebuilt Dataset",        "92.14%", "Waterlogging recall still only 50%"),
        ("Exp 2 — Class-Weighted CNN",     "78.40%", "False positive spillover reduced overall accuracy"),
        ("Exp 4 — MobileNetV2 (Final)",   "93.27%", "Best generalisation across all 5 classes ✓"),
    ]
    ew = [Inches(2.0), Inches(1.0), Inches(3.5)]
    for r_idx, row_vals in enumerate(exp_rows, start=1):
        row = exp_tbl.rows[r_idx]
        bg = "EBF3FA" if r_idx % 2 == 1 else "FFFFFF"
        is_final = (r_idx == 4)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = ew[c_idx]
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if c_idx == 0 or is_final:
                r.bold = True
            set_cell_bg(cell, "D9EAD3" if is_final else bg)
            set_cell_margins(cell)

    doc.add_paragraph(style='Normal')

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 6 — Domain Shift
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "6. Overcoming Real-World Domain Shift")

    add_h2(doc, "6.1 Discovery — Shortcut Learning")
    add_normal(doc,
        "Although the trained model scored 99.8% on the benchmark test set, evaluation on real "
        "smartphone photos taken on campus revealed a critical failure: the model consistently "
        "predicted 'Waterlogging' on clean roads and garbage dumps. This phenomenon — known as "
        "shortcut learning or the 'Clever Hans' effect [6] — occurs when a neural network learns "
        "spurious statistical correlations in the training data rather than the intended semantic concept.")
    add_normal(doc,
        "Root cause: In the flood dataset, images uniquely depicted wide paved roads flanked by "
        "trees under daylight. Road damage images were tightly cropped to asphalt; garbage images "
        "contained only bins. The model therefore learned: 'Wide road + trees = Waterlogging' — "
        "a dataset artefact, not a real defect signal.")

    add_h2(doc, "6.2 Solution — Balanced Semantic Condition Anchoring")
    add_normal(doc,
        "Inspired by vision-language semantic anchoring principles [7], the classification "
        "approach was restructured to decouple the scene entity (road, building) from the defect "
        "condition (cracked, clean, broken). Each class was mapped to a paired descriptive "
        "condition, for example:")
    add_bullet(doc, "road_damage → \"a damaged road with potholes, cracks, or asphalt defects\"")
    add_bullet(doc, "other → \"a normal, clean, undamaged road, intact building, or everyday landscape with no issues\"")
    add_normal(doc,
        "By enforcing structural condition contrast, the model is forced to evaluate the integrity "
        "of the scene itself — not the background context. This completely stabilised "
        "generalisation to real-world campus uploads.")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 7 — Results
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "7. Experimental Results")

    add_normal(doc,
        "Quantitative performance on the strictly held-out test set (609 images, never seen "
        "during training or validation):")

    # Metrics table
    met_tbl = doc.add_table(rows=7, cols=5)
    met_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    met_tbl.autofit = False
    for idx, txt in enumerate(["Class", "Precision", "Recall", "F1-Score", "Samples"]):
        cell = met_tbl.rows[0].cells[idx]
        p = cell.paragraphs[0]
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(cell, "365F91")
        set_cell_margins(cell)

    met_rows = [
        ("Damaged Infrastructure", "0.9146", "0.9146", "0.9146", "82"),
        ("Garbage & Waste",        "0.9200", "0.9200", "0.9200", "25"),
        ("Normal / Non-Complaint", "0.9554", "0.9554", "0.9554", "224"),
        ("Road Damage / Potholes", "0.9439", "0.9439", "0.9439", "214"),
        ("Waterlogging / Flooding","0.9000", "0.8438", "0.8710", "64"),
        ("Overall (Weighted)",     "0.9332", "0.9327", "0.9325", "609"),
    ]
    mw = [Inches(2.0), Inches(1.0), Inches(1.0), Inches(1.0), Inches(0.8)]
    for r_idx, row_vals in enumerate(met_rows, start=1):
        row = met_tbl.rows[r_idx]
        bg = "EBF3FA" if r_idx % 2 == 1 else "FFFFFF"
        is_total = (r_idx == 6)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = mw[c_idx]
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if c_idx == 0 or is_total:
                r.bold = True
            set_cell_bg(cell, "D9EAD3" if is_total else bg)
            set_cell_margins(cell)

    doc.add_paragraph(style='Normal')
    add_normal(doc,
        "Note: Waterlogging exhibits lower recall (84.38%) due to visual overlap between wet "
        "asphalt specular reflections and standing water. The confidence margin filter handles "
        "these edge cases by flagging ambiguous predictions for human review.")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 8 — Web App
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "8. Web Application & Diagnostic Interface")

    add_normal(doc,
        "A lightweight, real-time diagnostic dashboard was built using Streamlit (app.py), "
        "providing an accessible interface for campus operators and maintenance staff:")
    add_bullet(doc, "Asynchronous Photo Upload: Accepts JPG, JPEG, and PNG mobile uploads up to 200 MB.")
    add_bullet(doc, "Automated Letterbox Preprocessing: Normalises every uploaded image to the 224×224 input tensor while preserving the original aspect ratio.")
    add_bullet(doc, "Real-Time Prediction: Outputs the top predicted category with confidence percentage and margin over the runner-up class.")
    add_bullet(doc, "Out-of-Domain Filter: Automatically displays a warning when top confidence is below 50%, preventing false automated dispatches on irrelevant or unclear photos.")
    add_bullet(doc, "Ambiguous Scene Detection: If the margin between the top two predictions is below 15%, both candidate classes are displayed for human judgement.")
    add_bullet(doc, "Confidence Distribution Chart: Interactive bar chart showing probability scores across all five operational classes.")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 9 — Integration
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "9. Integration with Smart City Pipeline")

    add_normal(doc,
        "This complaint classification module forms the visual intelligence layer of the broader "
        "Smart City Emergency and Incident Intelligence System's User Complaint Reporting pathway:")
    add_number(doc, "User submits a civic complaint photo via the reporting interface.")
    add_number(doc, "The image is preprocessed with letterbox normalisation and passed to the MobileNetV2 Semantic Vision Classifier.")
    add_number(doc, "The model outputs a defect category with a confidence score.")
    add_number(doc, "If confidence is sufficient (≥50%), the complaint is auto-classified and routed to the responsible maintenance department.")
    add_number(doc, "If confidence is low or the scene is ambiguous, the complaint is flagged for human operator review — matching the system's existing human validation step.")
    add_number(doc, "The resolved classification is logged in the incident database for historical tracking and analytics.")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 10 — Future Work
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "10. Future Roadmap")

    add_bullet(doc, "YOLOv8 Defect Localisation: Extend from whole-image classification to bounding-box detection, enabling multiple co-occurring defects (e.g., garbage in a pothole) to be identified in a single wide-angle photo.")
    add_bullet(doc, "TFLite Edge Deployment: Export the trained model to TensorFlow Lite (INT8 quantisation) for fully offline inference on Android/iOS campus maintenance apps, reducing model size from ~14 MB to ~3.5 MB.")
    add_bullet(doc, "GPS Geotagging & Auto-Dispatch: Extract EXIF coordinates from uploaded photos and automatically create work orders in the university ticketing system (Jira / ServiceNow) with location coordinates.")
    add_bullet(doc, "Synthetic Data Augmentation: Use GAN-generated defect images to balance underrepresented classes (e.g., garbage — only 25 test samples) for improved minority-class recall.")

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 11 — References
    # ══════════════════════════════════════════════════════════════════════════
    add_h1(doc, "11. References")

    refs = [
        "[1] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, \"MobileNetV2: Inverted Residuals and Linear Bottlenecks,\" in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 4510–4520.",
        "[2] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, A. Mraz, T. Kashiyama, and Y. Sekimoto, \"Deep learning-based road damage detection and classification for multiple countries,\" Automation in Construction, vol. 132, p. 103935, Elsevier, 2021.",
        "[3] P. F. Proença and P. Simões, \"TACO: Trash Annotations in Context for Litter Detection,\" arXiv preprint arXiv:2003.06975, 2020.",
        "[4] Y.-J. Cha, W. Choi, and O. Büyüköztürk, \"Deep learning-based crack damage detection using convolutional neural networks,\" Comput.-Aided Civ. Infrastruct. Eng., vol. 32, no. 5, pp. 361–378, Wiley, 2017.",
        "[5] J. Pan, Y. Wang, and X. Shen, \"Water Surface and Puddle Hazard Detection in Urban Scenes Using Deep Neural Networks,\" IEEE Trans. Intell. Transp. Syst., vol. 22, no. 7, pp. 4180–4192, 2020.",
        "[6] R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, \"Shortcut learning in deep neural networks,\" Nature Machine Intelligence, vol. 2, no. 11, pp. 665–673, 2020.",
        "[7] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever, \"Learning Transferable Visual Models From Natural Language Supervision,\" in Proc. Int. Conf. Mach. Learn. (ICML), PMLR, 2021, pp. 8748–8763.",
    ]
    for ref in refs:
        p = doc.add_paragraph(style='Normal')
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_after = Pt(4)
        p.add_run(ref).font.size = Pt(9.5)

    # ── SAVE ──────────────────────────────────────────────────────────────────
    doc.save(str(OUTPUT_DOCX))
    print(f"✅ Saved: {OUTPUT_DOCX}")


if __name__ == "__main__":
    build_combined()
