"""Pack the slide PNGs in this folder into thrib_slides.pptx (16:9, one full-size image per slide).

Usage: python3 make_pptx.py   (standard library only)
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 12192000, 6858000  # 13.333 in x 7.5 in, in EMU
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
TREE = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
        '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')


def rels(items):
    body = "".join(f'<Relationship Id="{i}" Type="{REL}/{t}" Target="{target}"/>' for i, t, target in items)
    return f'{HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


def fill(color):
    return f'<a:solidFill><a:schemeClr val="{color}"/></a:solidFill>'


LINE = f'<a:ln w="9525">{fill("phClr")}</a:ln>'
EFFECT = "<a:effectStyle><a:effectLst/></a:effectStyle>"
FONT = '<a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/>'
COLORS = "".join(f'<a:{n}><a:srgbClr val="{v}"/></a:{n}>' for n, v in (
    ("dk1", "111827"), ("lt1", "FFFFFF"), ("dk2", "1F2937"), ("lt2", "F3F4F6"), ("accent1", "2563EB"), ("accent2", "EA580C"),
    ("accent3", "16A34A"), ("accent4", "7C3AED"), ("accent5", "DC2626"), ("accent6", "6B7280"), ("hlink", "2563EB"), ("folHlink", "7C3AED")))
THEME = (f'{HEAD}<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="memopt"><a:themeElements>'
         f'<a:clrScheme name="memopt">{COLORS}</a:clrScheme>'
         f'<a:fontScheme name="memopt"><a:majorFont>{FONT}</a:majorFont><a:minorFont>{FONT}</a:minorFont></a:fontScheme>'
         f'<a:fmtScheme name="memopt"><a:fillStyleLst>{fill("phClr") * 3}</a:fillStyleLst><a:lnStyleLst>{LINE * 3}</a:lnStyleLst>'
         f'<a:effectStyleLst>{EFFECT * 3}</a:effectStyleLst><a:bgFillStyleLst>{fill("phClr") * 3}</a:bgFillStyleLst></a:fmtScheme>'
         '</a:themeElements></a:theme>')
MASTER = (f'{HEAD}<p:sldMaster {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
          f'<p:spTree>{TREE}</p:spTree></p:cSld>'
          '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" '
          'accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
          '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>')
LAYOUT = (f'{HEAD}<p:sldLayout {NS} type="blank"><p:cSld name="Blank"><p:spTree>{TREE}</p:spTree></p:cSld>'
          '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')


def slide(name):
    return (f'{HEAD}<p:sld {NS}><p:cSld><p:spTree>{TREE}<p:pic><p:nvPicPr><p:cNvPr id="2" name="{name}"/>'
            '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{W}" cy="{H}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            '</p:pic></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')


def main():
    images = sorted(HERE.glob("thrib_*.png"))
    n = len(images)
    types = ('<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>')
    base = "application/vnd.openxmlformats-officedocument"
    overrides = [("/ppt/presentation.xml", f"{base}.presentationml.presentation.main+xml"),
                 ("/ppt/slideMasters/slideMaster1.xml", f"{base}.presentationml.slideMaster+xml"),
                 ("/ppt/slideLayouts/slideLayout1.xml", f"{base}.presentationml.slideLayout+xml"),
                 ("/ppt/theme/theme1.xml", f"{base}.theme+xml")]
    overrides += [(f"/ppt/slides/slide{i}.xml", f"{base}.presentationml.slide+xml") for i in range(1, n + 1)]
    types += "".join(f'<Override PartName="{p}" ContentType="{t}"/>' for p, t in overrides)
    ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 2}"/>' for i in range(1, n + 1))
    presentation = (f'{HEAD}<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
                    f'<p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="{W}" cy="{H}"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
    out = HERE / "thrib_slides.pptx"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", f'{HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">{types}</Types>')
        z.writestr("_rels/.rels", rels([("rId1", "officeDocument", "ppt/presentation.xml")]))
        z.writestr("ppt/presentation.xml", presentation)
        z.writestr("ppt/_rels/presentation.xml.rels", rels(
            [("rId1", "slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", "theme", "theme/theme1.xml")]
            + [(f"rId{i + 2}", "slide", f"slides/slide{i}.xml") for i in range(1, n + 1)]))
        z.writestr("ppt/theme/theme1.xml", THEME)
        z.writestr("ppt/slideMasters/slideMaster1.xml", MASTER)
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels(
            [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", "theme", "../theme/theme1.xml")]))
        z.writestr("ppt/slideLayouts/slideLayout1.xml", LAYOUT)
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels([("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")]))
        for i, image in enumerate(images, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", slide(image.stem))
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", rels(
                [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", "image", f"../media/image{i}.png")]))
            z.write(image, f"ppt/media/image{i}.png")
    print("wrote", out.name, "with", n, "slides")


if __name__ == "__main__":
    main()
