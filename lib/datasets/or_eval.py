# -*- coding: UTF-8 -*-
# --------------------------------------------------------
# Fast/er R-CNN
# Licensed under The MIT License [see LICENSE for details]
# Written by Bharath Hariharan
# --------------------------------------------------------
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import xml.etree.ElementTree as ET
import os
import pickle
import math
import numpy as np


def _shoelace_area(poly_xy):

    x = np.array([p[0] for p in poly_xy], dtype=np.float64)
    y = np.array([p[1] for p in poly_xy], dtype=np.float64)
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def poly_iou(p1, p2):

    coords1 = np.asarray(p1, dtype=np.float64).reshape(4, 2)
    coords2 = np.asarray(p2, dtype=np.float64).reshape(4, 2)

    poly1 = Polygon(coords1)
    poly2 = Polygon(coords2)

    if (not poly1.is_valid) or (not poly2.is_valid):

        poly1 = poly1.buffer(0)
        poly2 = poly2.buffer(0)
        if (not poly1.is_valid) or (not poly2.is_valid):
            return 0.0

    inter = poly1.intersection(poly2).area
    union = poly1.area + poly2.area - inter
    return float(inter / union) if union > 0 else 0.0


def robndbox_to_poly(cx, cy, w, h, angle_deg):

    angle = math.radians(float(angle_deg))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    dx = float(w) / 2.0
    dy = float(h) / 2.0
    corners = np.array([
        [+dx, +dy],
        [+dx, -dy],
        [-dx, -dy],
        [-dx, +dy],
    ], dtype=np.float64)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    rotated = (corners @ R.T) + np.array([float(cx), float(cy)], dtype=np.float64)
    return rotated.reshape(-1).tolist()  


def parse_rec_obb(filename):

    tree = ET.parse(filename)
    objects = []
    for obj in tree.findall('object'):
        obj_struct = {}
        name_node = obj.find('name')
        obj_struct['name'] = name_node.text.strip() if name_node is not None and name_node.text is not None else 'unknown'

        diff_node = obj.find('difficult')
        try:
            obj_struct['difficult'] = int(diff_node.text) if diff_node is not None and diff_node.text is not None else 0
        except ValueError:
            obj_struct['difficult'] = 0


        poly_node = obj.find('polygon')
        if poly_node is not None:
            coords = []
            for k in ['x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4', 'y4']:
                t = poly_node.find(k)
                if t is None or t.text is None:
                    coords = []
                    break
                coords.append(float(t.text) - 1.0)
            if len(coords) == 8:
                obj_struct['poly'] = coords
                objects.append(obj_struct)
                continue

        rob_node = obj.find('robndbox')
        if rob_node is not None:
            def _read_float(node, tag):
                t = node.find(tag)
                if t is None or t.text is None:
                    return None
                try:
                    return float(t.text)
                except ValueError:
                    return None

            cx = _read_float(rob_node, 'cx')
            cy = _read_float(rob_node, 'cy')
            w = _read_float(rob_node, 'w')
            h = _read_float(rob_node, 'h')
            angle = _read_float(rob_node, 'angle')
            if None not in (cx, cy, w, h, angle):
                obj_struct['poly'] = robndbox_to_poly(cx, cy, w, h, angle)
                objects.append(obj_struct)
                continue


        bbox = obj.find('bndbox')
        if bbox is not None:
            def _read_float(node, tag):
                t = node.find(tag)
                if t is None or t.text is None:
                    return None
                try:
                    return float(t.text)
                except ValueError:
                    return None
            xmin = _read_float(bbox, 'xmin')
            ymin = _read_float(bbox, 'ymin')
            xmax = _read_float(bbox, 'xmax')
            ymax = _read_float(bbox, 'ymax')
            if None not in (xmin, ymin, xmax, ymax):
                rect = np.array([
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ], dtype=np.float64).reshape(-1).tolist()
                obj_struct['poly'] = rect
                objects.append(obj_struct)
                continue

    return objects


def voc_ap(rec, prec, use_07_metric=False):

    if use_07_metric:
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            p = 0.0 if np.sum(rec >= t) == 0 else np.max(prec[rec >= t])
            ap += p / 11.0
    else:
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def _read_detections(detfile):

    with open(detfile, 'r') as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]
    splitlines = [l.split() for l in lines]

    image_ids = []
    scores = []
    polys = []
    for toks in splitlines:
        if len(toks) >= 10:

            image_ids.append(toks[0])
            scores.append(float(toks[1]))
            coords = list(map(float, toks[2:10]))
            polys.append(coords)
        elif len(toks) == 7:

            image_ids.append(toks[0])
            scores.append(float(toks[1]))
            cx, cy, w, h, angle = map(float, toks[2:7])
            coords = robndbox_to_poly(cx, cy, w, h, angle)
            polys.append(coords)
        else:

            continue

    confidence = np.array(scores, dtype=np.float64)
    BB = np.array(polys, dtype=np.float64) if len(polys) > 0 else np.zeros((0, 8), dtype=np.float64)
    return image_ids, confidence, BB


def voc_eval(detpath,
             annopath,
             imagesetfile,
             classname,
             cachedir,
             ovthresh=0.5,
             use_07_metric=False):

    if not os.path.isdir(cachedir):
        os.mkdir(cachedir)
    cachefile = os.path.join(cachedir, f'{os.path.basename(imagesetfile)}_annots_obb.pkl')


    with open(imagesetfile, 'r') as f:
        imagenames = [x.strip() for x in f.readlines()]

    recs = {}
    for i, imagename in enumerate(imagenames):
        recs[imagename] = parse_rec_obb(annopath.format(imagename))
        if i % 100 == 0:
            print('Reading annotation for {:d}/{:d}'.format(i + 1, len(imagenames)))
    print('Saving cached annotations to {:s}'.format(cachefile))
    with open(cachefile, 'wb') as f:
        pickle.dump(recs, f)


    class_recs = {}
    npos = 0
    for imagename in imagenames:
        R_all = recs[imagename]
        R = [obj for obj in R_all if obj['name'] == classname]
        polys = np.array([x['poly'] for x in R], dtype=np.float64)
        difficult = np.array([x['difficult'] for x in R], dtype=np.bool_) if len(R) > 0 else np.array([], dtype=np.bool_)
        det = [False] * len(R)
        npos += int(np.sum(~difficult))  
        class_recs[imagename] = {'polys': polys, 'difficult': difficult, 'det': det}


    detfile = detpath.format(classname)
    image_ids, confidence, BB = _read_detections(detfile)

    nd = len(image_ids)
    tp = np.zeros(nd, dtype=np.float64)
    fp = np.zeros(nd, dtype=np.float64)

    if BB.shape[0] > 0:

        sorted_ind = np.argsort(-confidence)
        BB = BB[sorted_ind, :]
        image_ids = [image_ids[x] for x in sorted_ind]

        for d in range(nd):
            img_id = image_ids[d]
            R = class_recs.get(img_id, {'polys': np.zeros((0, 8), dtype=np.float64),
                                        'difficult': np.zeros((0,), dtype=np.bool_),
                                        'det': []})
            bb = BB[d, :].astype(np.float64)
            ovmax = -np.inf
            jmax = -1
            BBGT = R['polys']

            if BBGT.size > 0:

                overlaps = np.array([poly_iou(bb, BBGT[j, :]) for j in range(BBGT.shape[0])], dtype=np.float64)
                jmax = int(np.argmax(overlaps))
                ovmax = float(overlaps[jmax])

            if ovmax > ovthresh:

                if not (len(R['difficult']) > 0 and R['difficult'][jmax]):
                    if len(R['det']) == 0:
                        R['det'] = [False] * BBGT.shape[0]
                    if not R['det'][jmax]:
                        tp[d] = 1.0
                        R['det'][jmax] = 1
                    else:
                        fp[d] = 1.0
            else:
                fp[d] = 1.0

    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    rec = tp / float(max(npos, 1))
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    ap = voc_ap(rec, prec, use_07_metric)
    return rec, prec, ap


def voc_eval_obb_with_score_thresh(detpath,
                                   annopath,
                                   imagesetfile,
                                   classname,
                                   cachedir,
                                   ovthresh=0.5,
                                   use_07_metric=False,
                                   score_thresh=0.3):

    if not os.path.isdir(cachedir):
        os.mkdir(cachedir)
    cachefile = os.path.join(cachedir, f'{os.path.basename(imagesetfile)}_annots_obb.pkl')

    with open(imagesetfile, 'r') as f:
        imagenames = [x.strip() for x in f.readlines()]

    recs = {}
    for i, imagename in enumerate(imagenames):
        recs[imagename] = parse_rec_obb(annopath.format(imagename))
        if i % 100 == 0:
            print('Reading annotation for {:d}/{:d}'.format(i + 1, len(imagenames)))
    print('Saving cached annotations to {:s}'.format(cachefile))
    with open(cachefile, 'wb') as f:
        pickle.dump(recs, f)

    class_recs = {}
    npos = 0
    for imagename in imagenames:
        R = [obj for obj in recs[imagename] if obj['name'] == classname]
        polys = np.array([x['poly'] for x in R], dtype=np.float64)
        det = [False] * len(R)
        npos += len(R)
        class_recs[imagename] = {'polys': polys, 'det': det}


    detfile = detpath.format(classname)
    image_ids, confidence, BB = _read_detections(detfile)

    keep = confidence > float(score_thresh)
    image_ids = [image_ids[x] for x in np.where(keep)[0]]
    confidence = confidence[keep]
    BB = BB[keep, :]

    nd = len(image_ids)
    tp = np.zeros(nd, dtype=np.float64)
    fp = np.zeros(nd, dtype=np.float64)

    if BB.shape[0] > 0:
        sorted_ind = np.argsort(-confidence)
        BB = BB[sorted_ind, :]
        image_ids = [image_ids[x] for x in sorted_ind]

        for d in range(nd):
            R = class_recs.get(image_ids[d], {'polys': np.zeros((0, 8), dtype=np.float64),
                                              'det': []})
            bb = BB[d, :].astype(np.float64)
            ovmax = -np.inf
            jmax = -1
            BBGT = R['polys']

            if BBGT.size > 0:
                overlaps = np.array([poly_iou(bb, BBGT[j, :]) for j in range(BBGT.shape[0])], dtype=np.float64)
                jmax = int(np.argmax(overlaps))
                ovmax = float(overlaps[jmax])

            if ovmax > ovthresh:
                if len(R['det']) == 0:
                    R['det'] = [False] * BBGT.shape[0]
                if not R['det'][jmax]:
                    tp[d] = 1.0
                    R['det'][jmax] = 1
                else:
                    fp[d] = 1.0
            else:
                fp[d] = 1.0

    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    rec = tp / float(max(npos, 1))
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    ap = voc_ap(rec, prec, use_07_metric)

    if len(prec) > 0 and len(rec) > 0:
        P = float(prec[-1])
        R = float(rec[-1])
        F1 = float(2 * P * R / (P + R + 1e-8))
    else:
        P = R = F1 = 0.0
    return rec, prec, ap, (P, R, F1)