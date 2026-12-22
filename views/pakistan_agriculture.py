"""Page 6 - Pakistan Agriculture (general reference information, NOT model output)."""
import streamlit as st

from utils import services, ui
from utils.config import CROP_INFO, FEATURE_SHORT, FEATURE_UNITS, FEATURES

raw, df, quality, _ = services.get_data()
label = services.crop_label

# General agricultural reference information (curated summary, not derived from the model).
PROVINCES = {
    "Punjab": {
        "zone": "INDUS PLAINS",
        "summary": "Pakistan's largest agricultural province. Canal-irrigated alluvial plains support major wheat, "
                   "rice, cotton and sugarcane areas. Conditions and sowing dates vary by district.",
        "districts": "Faisalabad, Multan, Gujranwala, Bahawalpur",
        "rabi": ["Gandum", "Chana", "Sarson", "Aloo", "Masoor"],
        "kharif": ["Chawal", "Kapas", "Ganna", "Makki", "Moong"],
        "climate": "Semi-arid to sub-humid; hot summers, cool winters; monsoon rainfall higher in the north-east.",
        "soil": "Mostly alluvial loams, generally alkaline; salinity in parts of the canal command areas.",
        "considerations": "Canal and groundwater irrigation; cotton belt in the south, basmati rice belt in the north-east; chickpea in rain-fed Thal.",
    },
    "Sindh": {
        "zone": "LOWER INDUS",
        "summary": "Hot, arid lower Indus plain dependent on barrage-fed canal irrigation. Rice and cotton dominate "
                   "Kharif; wheat is the main Rabi crop.",
        "districts": "Larkana, Hyderabad, Sanghar, Mirpur Khas",
        "rabi": ["Gandum", "Sarson", "Chana"],
        "kharif": ["Chawal", "Kapas", "Ganna"],
        "climate": "Arid and hot, among the highest summer temperatures in the country; low and erratic rainfall.",
        "soil": "Alluvial soils; waterlogging and salinity are common constraints.",
        "considerations": "Water availability from Sukkur, Guddu and Kotri barrages; heat stress; drainage and salinity management.",
    },
    "Khyber Pakhtunkhwa": {
        "zone": "VALLEYS & HIGHLANDS",
        "summary": "Diverse topography: irrigated valleys such as Peshawar and Mardan alongside large rain-fed and "
                   "mountain areas. Maize is a key Kharif crop.",
        "districts": "Peshawar, Mardan, Swat, Dera Ismail Khan",
        "rabi": ["Gandum", "Sarson", "Chana"],
        "kharif": ["Makki", "Chawal", "Ganna", "Aloo"],
        "climate": "Ranges from hot plains in the south to temperate and cold highlands in the north.",
        "soil": "Valley alluvium and loess; thinner soils and erosion risk on slopes.",
        "considerations": "Much cropland is rain-fed; highland potatoes are grown in summer; sowing windows shift with altitude.",
    },
    "Balochistan": {
        "zone": "ARID UPLANDS",
        "summary": "Largest province by area but water-scarce. Canal-irrigated Nasirabad plain grows rice and wheat; "
                   "uplands rely on tube wells and karez systems.",
        "districts": "Nasirabad, Jaffarabad, Quetta, Lasbela",
        "rabi": ["Gandum", "Chana", "Sarson"],
        "kharif": ["Chawal", "Kapas", "Moong"],
        "climate": "Arid to hyper-arid; very low rainfall, hot lowlands and cold upland winters.",
        "soil": "Sandy to loamy soils, often low in organic matter.",
        "considerations": "Groundwater depletion; the province is also known for horticulture (dates, apples, grapes) not covered by this model.",
    },
}
SEASONS = {
    "Rabi": {"sub": "Cool season", "window": "Sown Oct–Dec, harvested Mar–May"},
    "Kharif": {"sub": "Warm / monsoon season", "window": "Sown Apr–Jul, harvested Sep–Nov"},
}

ui.page_header("Field context", "Pakistan Agriculture",
               "Explore crop seasons and growing conditions across Pakistan's agricultural regions.")

ui.note("Reference information – not model output",
        "This page summarises general agricultural knowledge for context. The AgriMaster AI model was trained only on "
        "N, P, K, temperature, humidity, pH and rainfall; it has <b>no knowledge of province, district or season</b>, "
        "and these selections do not change its predictions.", kind="warn")

with st.container(key="card_regions"):
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    with h1:
        ui.card_title("Growing regions", "Compare seasonal crops across four provinces.")
    with h2:
        season = st.segmented_control("Season", ["All", "Rabi", "Kharif"], default="All", key="pk_season",
                                      label_visibility="collapsed") or "All"
    prov = st.pills("Province", list(PROVINCES), default="Punjab", key="pk_prov",
                    label_visibility="collapsed") or "Punjab"

p = PROVINCES[prov]
l, r = st.columns([1.75, 1], gap="medium")
with l:
    with st.container(key="tint_prov"):
        st.markdown(f'<div class="prov-eyebrow">{ui.icon("pin", 14)} {p["zone"]}</div>'
                    f'<div class="prov-name">{ui.esc(prov)}</div><div class="rec-text">{ui.esc(p["summary"])}</div>'
                    f'<div class="hr"></div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for col, s_name in zip(cols, ["Rabi", "Kharif"]):
            crops = p["rabi"] if s_name == "Rabi" else p["kharif"]
            dim = " dim" if season not in ("All", s_name) else ""
            col.markdown(f'<div class="season{dim}"><h4>{s_name}</h4><div class="s-sub">{SEASONS[s_name]["sub"]}</div>'
                         f'<div class="s-crops">{" · ".join(ui.esc(label(c, "English")) for c in crops)}</div>'
                         f'<div class="muted" style="margin-top:.5rem">{SEASONS[s_name]["window"]}</div></div>',
                         unsafe_allow_html=True)
with r:
    with st.container(key="card_plan"):
        ui.card_title("Planning considerations", "Context to check before using a prediction.")
        st.markdown(
            f'<div class="consider">{ui.icon("sun", 16)}<div><b>Climate</b><div>{ui.esc(p["climate"])}</div></div></div>'
            f'<div class="consider">{ui.icon("leaf", 16)}<div><b>Soil</b><div>{ui.esc(p["soil"])}</div></div></div>'
            f'<div class="consider">{ui.icon("drop", 16)}<div><b>Regional notes</b><div>{ui.esc(p["considerations"])}</div></div></div>'
            f'<div class="consider">{ui.icon("clock", 16)}<div><b>Season timing</b><div>Compare sowing windows with '
            f'local extension-service guidance; dates vary by district and year.</div></div></div>',
            unsafe_allow_html=True)

with st.container(key="card_compare"):
    ui.card_title("Province comparison", "Representative crop context, not an exhaustive regional inventory.")
    show_rabi, show_kharif = season in ("All", "Rabi"), season in ("All", "Kharif")
    headers = ["Province", "Illustrative districts"] + (["Rabi crops"] if show_rabi else []) + \
              (["Kharif crops"] if show_kharif else []) + ["Regional considerations"]
    rows = []
    for name, v in PROVINCES.items():
        row = [name, v["districts"]]
        if show_rabi:
            row.append(", ".join(label(c, "English") for c in v["rabi"]))
        if show_kharif:
            row.append(", ".join(label(c, "English") for c in v["kharif"]))
        row.append(v["considerations"])
        rows.append(row)
    ui.html_table(headers, rows)

# Bridge to the data: actual dataset conditions for crops typical of the selected season.
with st.container(key="card_bridge"):
    s_crops = [c for c, info in CROP_INFO.items()
               if season == "All" or season.lower() in info["season"].lower()
               or (season == "Rabi" and c == "Aloo")]
    ui.card_title("Dataset conditions for these crops",
                  f"Average readings in the training dataset · {season if season != 'All' else 'all seasons'} crops")
    means = df[df["label"].isin(s_crops)].groupby("label")[FEATURES].mean()
    rows = [[f"{CROP_INFO[c]['emoji']} {label(c)}", CROP_INFO[c]["season"]] +
            [f"{means.loc[c, f]:.1f}" for f in FEATURES] for c in means.index]
    ui.html_table(["Crop", "Typical season"] + [f"{FEATURE_SHORT[f]} ({FEATURE_UNITS[f]})" for f in FEATURES], rows)
    st.markdown('<div class="muted">Season tags are general reference labels; the averages are computed from the '
                'dataset. Use the Crop Predictor with your own field readings for a model recommendation.</div>',
                unsafe_allow_html=True)
    if st.button("Check a field in the Crop Predictor  →", type="primary"):
        st.switch_page("views/crop_predictor.py")
