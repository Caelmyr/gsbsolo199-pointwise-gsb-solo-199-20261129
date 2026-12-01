"""Independent mat stock surface and stock condition measurements."""
import numpy as np
from scipy.ndimage import label

from . import lamp_bias
from .colour import luminance_from_frame,rgb_lab
from .cover import share,summaries
from .spatial import read_polygon
from .tab_receipt import box_for,box_members,checked_box,same_grid
from .values import InputError,integer,rounded,value_range


def limit(options):
    return value_range(options.get("paper_light_floor",.48),"Bright mat stock light",0.,1.)


def patch_summary(lux,valid,scope,cutoff):
    values=lux[scope&valid]
    if len(values):
        q10,q50,q90=np.percentile(values,[10,50,90])
        typical,spread=rounded(q50,7),rounded(q90-q10,7)
    else:
        typical=spread=None
    return {"stock_pixels":int(scope.sum()),"observed_pixels":len(values),
            "original_coverage":share(len(values),scope.sum()),"bright_sites":int((values>=cutoff).sum()),
            "typical_light":typical,"central_light_span":spread}


def stock_patch(frame,options,bounds,title,save=False):
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    measured=scope&valid
    cutoff=limit(options)
    report={"title":title,"annotation":outline,"statistics":patch_summary(lux,valid,scope,cutoff),
            "legend":"Reads actual reflected light from a marked area of mat stock."}
    if save:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"paper_light_floor":cutoff}
    return report,{"main":np.where(measured,lux,np.nan),"support":measured,
                   "selection":measured&(lux>=cutoff),"uncertain":scope&~valid}


def paper_ledger(frame,options):
    return stock_patch(frame,options,box_for(frame,options),"Mat stock ledger",True)


def paper_repeat(frame,options):
    guide=options.get("paper_finding")
    if guide is None:
        return stock_patch(frame,options,box_for(frame,options),"Mat stock repeat")
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Measure the same original mat stock grid.")
    return stock_patch(frame,guide,checked_box(frame,guide.get("bounds_xyxy")),"Mat stock repeat")


def paper_bands(frame,options):
    bounds=box_for(frame,options)
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    cutoff=limit(options)
    left,top,right,bottom=bounds
    stride=integer(options.get("band_px",10),"Original mat stock strip height",1,100)
    table=[]
    for y in range(top,bottom+1,stride):
        stop=min(bottom+1,y+stride)
        sample=np.s_[y:stop,left:right+1]
        table.append({"first_original_row":y,"last_original_row":stop-1,
                      **patch_summary(lux[sample],valid[sample],scope[sample],cutoff)})
    actual=scope&valid
    return {
        "title":"Native mat stock bands","annotation":outline,"bands":table,
        "statistics":{"native_bands":len(table),"observed_pixels":int(actual.sum())},
        "legend":"Reports fixed original bands without substituting plate colors for missing sites.",
    },{"main":np.where(actual,lux,np.nan),"support":actual,"selection":actual&(lux>=cutoff)}


def paper_spots(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    lux,valid=luminance_from_frame(frame)
    actual=scope&valid
    cutoff=value_range(options.get("dark_floor",.23),"Original upper dark mark light",0.,1.)
    marked=actual&(lux<=cutoff)
    groups,n=label(marked)
    threshold=integer(options.get("minimum_pixels",6),"Minimum measured plate mark area",1,16000)
    items=summaries(groups,lux,frame.metadata.mm_per_pixel,threshold,120)
    return {"title":"Native mat stock marks","annotation":outline.tolist(),"components":items,
        "statistics":{"observed_pixels":int(actual.sum()),"dark_paper_sites":int(marked.sum()),
                      "observed_groups":n,"listed_groups":len(items)},
        "legend":"Measures original dark markings separately from unavailable photo evidence."}, {
        "main":np.where(actual,lux,np.nan),"support":actual,
        "selection":np.isin(groups,[item["patch"] for item in items]),"uncertain":scope&~valid}


def paper_cells(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    actual=scope&frame.valid
    lab=rgb_lab(frame.rgb)
    step=integer(options.get("cell_px",14),"Width of each original mat stock cell",3,120)
    plane=np.full(frame.shape,np.nan)
    values=[]
    for y in range(0,frame.shape[0],step):
        for x in range(0,frame.shape[1],step):
            patch=np.s_[y:y+step,x:x+step]
            keep=actual[patch]
            measured=lab[patch][keep]
            if not len(measured):
                continue
            color=np.median(measured,axis=0)
            plane[patch][keep]=color[0]
            values.append({"original_x":x,"original_y":y,"observed_sites":len(measured),
                           "median_lab":[rounded(value,7) for value in color]})
    return {
        "title":"Native mat stock color cells","annotation":outline.tolist(),"cells":values,
        "statistics":{"paper_cells":len(values),"observed_pixels":int(actual.sum())},
        "legend":"Reads fixed cell colors from actual supported mat stock pixels."}, {
        "main":plane,"support":actual,"selection":actual}


def _workspace_bounds(options, boundary, shape):
    raw = options.get("workspace_xyxy")
    if raw is None:
        xs = [int(round(point[0])) for point in boundary]
        ys = [int(round(point[1])) for point in boundary]
        left, right = max(0, min(xs)), min(shape[1] - 1, max(xs))
        top, bottom = max(0, min(ys)), min(shape[0] - 1, max(ys))
        return [left, top, right, bottom]
    values = raw if isinstance(raw, (list, tuple)) else None
    if values is None or len(values) != 4:
        raise InputError("Provide the work area as left, top, right, bottom pixel coordinates.")
    height, width = shape
    left = integer(values[0], "Work area left", 0, width - 1)
    top = integer(values[1], "Work area top", 0, height - 1)
    right = integer(values[2], "Work area right", left, width - 1)
    bottom = integer(values[3], "Work area bottom", top, height - 1)
    if right <= left or bottom <= top:
        raise InputError("The framed work area must cover at least one pixel.")
    return [left, top, right, bottom]


def _strip_masks(strips, shape):
    retained = np.zeros(shape, dtype=bool)
    control = np.zeros(shape, dtype=bool)
    for strip in strips:
        section = np.s_[strip["top"]:strip["bottom"] + 1, strip["column"]]
        control[section] = True
        if strip["retained"]:
            retained[section] = True
    return retained, control


def _check_mask(checks, shape):
    mask = np.zeros(shape, dtype=bool)
    for check in checks:
        rows, cols, disk = lamp_bias._disk_pixels(shape, check)
        mask[rows, cols][disk] = True
    return mask


def _checks_inside(checks, workspace):
    left, top, right, bottom = workspace
    for check in checks:
        if not (left <= check["x"] <= right and top <= check["y"] <= bottom):
            raise InputError("Re-check positions must lie inside the framed work area.")


def paper_change(first,second,options):
    same_grid(first,second)
    outline,scope=read_polygon(options.get("points"),first.shape)
    if "lamp_strips" not in options:
        # Legacy paired light-difference behaviour, kept byte-for-byte reproducible.
        a,va=luminance_from_frame(first)
        b,vb=luminance_from_frame(second)
        actual=scope&va&vb
        shift=np.where(actual,b-a,np.nan)
        cutoff=value_range(options.get("paper_change_limit",.09),"Minimum mat stock light change",.001,1.)
        gain=actual&(shift>=cutoff)
        loss=actual&(shift<=-cutoff)
        return {
            "title":"Paired mat stock change","annotation":outline.tolist(),
            "statistics":{"same_original_sites":int(actual.sum()),"original_coverage":share(actual.sum(),scope.sum()),
                          "brighter_sites":int(gain.sum()),"darker_sites":int(loss.sum()),
                          "mean_light_change":rounded(shift[actual].mean(),7) if actual.any() else None},
            "legend":"Provides the signed light change from two independently measured original plate images.",
        },{"main":shift,"support":actual,"selection":gain,"unusual":loss,"uncertain":scope&~actual}

    workspace=_workspace_bounds(options, outline, first.shape)
    left,top,right,bottom=workspace
    if not np.any(scope):
        raise InputError("The comparison region contains no pixel centres.")
    strips_spec=lamp_bias.parse_strips(options["lamp_strips"], first.shape, (left,right))
    checks_spec=lamp_bias.parse_checks(options.get("recheck_points"), first.shape)
    _checks_inside(checks_spec, workspace)
    old_grey,new_grey,shared=lamp_bias.grey_planes(first,second)
    raw_grey=np.where(shared,new_grey-old_grey,np.nan)
    actual=scope&shared
    strips=[lamp_bias._strip_reading(strip,old_grey,new_grey,shared) for strip in strips_spec]
    chosen,_=lamp_bias.choose_lamp_line(strips,(left,right))
    retained_mask,control_mask=_strip_masks(strips_spec,first.shape)
    check_mask=_check_mask(checks_spec,first.shape)
    total_shared=int(actual.sum())
    if chosen is None:
        corrected=np.where(actual,raw_grey,np.nan)
        lamp=np.full(first.shape,np.nan)
        report={
            "title":"Paired mat stock change","annotation":outline.tolist(),
            "workspace_xyxy":workspace,
            "statistics":{
                "same_original_sites":total_shared,
                "original_coverage":share(total_shared,scope.sum()),
                "retained_strips":0,"calibrated":False,
                "median_raw_difference_grey":rounded(float(np.nanmedian(raw_grey[actual])),4) if actual.any() else None,
            },
            "control_strips":strips,
            "decision":{"usable":False,
                        "reason":"Fewer than two retained control strips admit a lamp line within one grey level "
                                "and the 32 grey-level work-area correction limit."},
            "legend":"Raw new-minus-old grey levels are shown because no admissible lamp-bias line was found.",
        }
        arrays={"main":corrected,"support":actual,"raw_change":np.where(actual,raw_grey,np.nan),
                "lamp_bias":lamp,"selection":control_mask&actual,"retained":retained_mask&actual,
                "checks":check_mask,"uncertain":scope&~actual}
        if checks_spec:
            readings=[lamp_bias.check_reading(check,old_grey,new_grey,first,second) for check in checks_spec]
            report["recheck_preview"]={"outcome":"not_calibrated","points":readings}
        return report,arrays

    intercept,slope=chosen["intercept"],chosen["slope"]
    lamp=lamp_bias.lamp_plane(first.shape,intercept,slope,left,right)
    corrected=np.where(actual,raw_grey-lamp,np.nan)
    darkened=actual&(corrected<=-lamp_bias.DARKENING_LEVELS)
    readings=[lamp_bias.check_reading(check,old_grey,new_grey,first,second) for check in checks_spec]
    retained_readings=[strip for strip in strips if strip["retained"]]
    strip_columns=chosen["fitted_columns"]
    fit_residuals=[rounded(intercept+slope*strip["column"]-strip["median_raw_difference"],4)
                   for strip in retained_readings if strip["median_raw_difference"] is not None]
    report={
        "title":"Paired mat stock change","annotation":outline.tolist(),
        "workspace_xyxy":workspace,
        "statistics":{
            "same_original_sites":total_shared,
            "original_coverage":share(total_shared,scope.sum()),
            "retained_strips":chosen["retained_count"],
            "shared_control_points":sum(strip["shared_points"] for strip in retained_readings),
            "median_corrected_difference_grey":rounded(float(np.nanmedian(corrected[actual])),4) if actual.any() else None,
            "darker_sites_17_grey":int(darkened.sum()),
            "max_abs_lamp_correction_grey":chosen["max_abs_correction"],
            "calibrated":True,
        },
        "control_strips":[
            {**strip,
             "workspace_position":rounded(lamp_bias.workspace_position(strip["column"],left,right),4),
             "lamp_fit":rounded(intercept+slope*strip["column"],4) if strip["retained"] and strip["median_raw_difference"] is not None else None}
            for strip in strips
        ],
        "lamp_bias_line":{
            "intercept_grey":rounded(intercept,5),"slope_grey_per_column":rounded(slope,7),
            "fitted_columns":strip_columns,"fit_residuals_grey":fit_residuals,
            "left_bias_grey":rounded(intercept+slope*left,4),"right_bias_grey":rounded(intercept+slope*right,4),
            "max_abs_correction_grey":chosen["max_abs_correction"],
            "fit_tolerance_grey":lamp_bias.FIT_TOLERANCE,
            "workspace_correction_limit_grey":lamp_bias.MAX_CORRECTION,
        },
        "decision":{"usable":True,
                    "reason":"The adopted lamp-bias line fits every retained control strip within one grey level "
                            "and never exceeds 32 grey levels of correction across the work area."},
        "legend":"Corrected change equals observed new-minus-old grey minus the lamp-bias line; negative values are darker.",
    }
    if readings:
        report["recheck_preview"]=lamp_bias.evaluate_checks(checks_spec,readings,strips,left,right,chosen)
    arrays={"main":corrected,"support":actual,"raw_change":np.where(actual,raw_grey,np.nan),
            "lamp_bias":np.where(actual,lamp,np.nan),"selection":control_mask&actual,
            "retained":retained_mask&actual,"checks":check_mask,"unusual":darkened,
            "uncertain":scope&~actual}
    return report,arrays


def recheck_lamp_change(store,result,payload):
    """Recompute the two-point darkening review from the saved finding's photos.

    Every admissible lamp-bias line is tested, so an order-preview line can
    never be treated as the only evidence.
    """
    if result.operation!="paper-change" or "lamp_strips" not in result.params:
        raise InputError("Open a saved lamp-bias Paired mat stock change finding.")
    handles=store.verify_result_sources(result)
    first,second=(store.load_frame(handle) for handle in handles)
    params=dict(result.params)
    checks=lamp_bias.parse_checks(payload.get("recheck_points"), first.shape)
    if len(checks)!=2:
        raise InputError("Mark the two original positions to re-check.")
    workspace=result.report["workspace_xyxy"]
    left,right=workspace[0],workspace[2]
    _checks_inside(checks, workspace)
    params["recheck_points"]=payload.get("recheck_points")
    strips_spec=lamp_bias.parse_strips(params["lamp_strips"], first.shape, (left,right))
    old_grey,new_grey,shared=lamp_bias.grey_planes(first,second)
    strips=[lamp_bias._strip_reading(strip,old_grey,new_grey,shared) for strip in strips_spec]
    chosen,_=lamp_bias.choose_lamp_line(strips,(left,right))
    if chosen is None:
        raise InputError("The retained control strips no longer admit a lamp line within the stated limits.")
    readings=[lamp_bias.check_reading(check,old_grey,new_grey,first,second) for check in checks]
    verdict=lamp_bias.evaluate_checks(checks,readings,strips,left,right,chosen)
    verdict["result_id"]=result.id
    return verdict
