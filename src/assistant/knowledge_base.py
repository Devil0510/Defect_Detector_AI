"""
Curated Reference Knowledge Base for Steel Surface Defects.

Provides domain-specific metallurgical definitions, potential manufacturing root causes,
preventive measures, and recommended physical/metallographic follow-up inspections
for the 6 NEU-DET surface defect classes.

Scientific References & Standards:
- ASM International Handbook, Volume 11: Failure Analysis and Prevention (2002).
- AISE: Association of Iron and Steel Engineers, Flat Rolled Products Defect Manual.
- EN 10163-1 / EN 10163-2: Delivery conditions for surface finish of hot-rolled steel plates.
- ASTM E45: Standard Test Methods for Determining the Inclusion Content of Steel.
- ASTM A6 / A6M: Standard Specification for General Requirements for Rolled Structural Steel.
"""

from typing import Dict, Any, List, Optional

DEFECT_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "scratches": {
        "display_name": "Scratches / Mechanical Gouges",
        "morphology": "Linear, furrow-like surface depressions or score marks, predominantly aligned with the strip rolling or transfer direction.",
        "possible_causes": [
            "Abrasive contact with worn mill entry/exit guide tables or apron plates.",
            "Foreign metallic particulate trapped in pinch rolls or bridle rolls.",
            "Tension reel slippage during high-speed coiling operations.",
            "Inter-wrap friction during coil transport or improper handling tongs."
        ],
        "preventive_measures": [
            "Inspect and regrind or re-align mill table side guides and pass-line aprons.",
            "Implement automated roll wiper inspections to prevent abrasive debris accumulation.",
            "Optimize coiler tension control loops to eliminate inter-wrap slippage.",
            "Ensure nylon or polyurethane buffer sleeves on crane lifting c-hooks."
        ],
        "follow_up_inspections": [
            "Contact stylus profilometry (e.g., ISO 4287 / ISO 13565) to measure groove depth relative to EN 10163 permissible limits.",
            "Magnetic particle inspection (MPI) or Eddy Current testing along groove tips to verify absence of notch-induced cracking.",
            "Optical cross-section metallography if severe to determine loss of effective plate gauge."
        ],
        "standard_references": [
            "EN 10163-2 (Surface Finish of Hot-Rolled Plates - Scratches and Grooves)",
            "ASM Handbook Vol 11: Wear Failures and Abrasive Score Marks"
        ]
    },
    "patches": {
        "display_name": "Patches / Localized Oxide Crusts",
        "morphology": "Irregular, plateau-like surface areas of altered reflectivity or localized oxide crust, showing distinct boundaries against nominal steel background.",
        "possible_causes": [
            "Localized secondary scale buildup caused by non-uniform laminar cooling.",
            "Local roll sticking or roll-pickup transfer during hot finishing passes.",
            "Delayed transfer between roughing and finishing mills under atmospheric oxygen.",
            "Uneven slab temperature causing differential oxide growth rate."
        ],
        "preventive_measures": [
            "Calibrate run-out table laminar cooling spray headers for uniform transverse cooling.",
            "Monitor roll surface condition and lubrication to prevent work roll pickup.",
            "Optimize slab reheat residence time to suppress excessive wüstite/hematite layer growth.",
            "Verify roll cooling water flow to prevent localized thermal crowning."
        ],
        "follow_up_inspections": [
            "Cross-sectional metallography after standard Nital etching to examine scale-matrix interface.",
            "Scanning Electron Microscopy with Energy Dispersive Spectroscopy (SEM-EDS) for oxide composition.",
            "Mechanical bend testing to confirm adhesion and absence of underlying decarbonization."
        ],
        "standard_references": [
            "AISE Flat Rolled Products Defect Manual: Patches and Surface Crusts",
            "ASM Handbook Vol 11: High-Temperature Oxidation and Scale Defect Analysis"
        ]
    },
    "pitted_surface": {
        "display_name": "Pitted Surface / Micro-Depressions",
        "morphology": "Dispersed clusters of small crater-like depressions, cavities, or severe local roughness resulting in degraded surface smoothness.",
        "possible_causes": [
            "Plucking out of rolled-in primary scale during pickling (acid over-pickling of oxidized substrate).",
            "High-pressure hydraulic descaling nozzle erosion or impingement pulsation.",
            "Work roll surface micro-spalling or thermal fatigue spalling on finishing stands.",
            "Localized galvanic or atmospheric corrosion during extended wet coil storage."
        ],
        "preventive_measures": [
            "Regulate acid pickling bath temperature, speed, and acid inhibitor concentration.",
            "Inspect descaling headers for nozzle clogging, erosion, and improper standoff distances.",
            "Enforce strict roll tonnage retirement limits before thermal spalling threshold.",
            "Maintain dry, temperature-controlled warehouse storage with corrosion inhibitors."
        ],
        "follow_up_inspections": [
            "3D optical confocal surface profilometry to quantify maximum pit depth (Rv) and area roughness (Sa).",
            "Comparison with EN 10163 Class A/B permissible depression tolerances based on nominal plate thickness.",
            "Cross-sectional microscopic check to verify no residual acid entrapment in cavities."
        ],
        "standard_references": [
            "EN 10163-2 (Depressions and Pitting Tolerances)",
            "ASTM A6 / A6M: Surface Quality Requirements for Structural Rolled Steel",
            "ISO 4287: Geometrical Product Specifications - Surface Texture"
        ]
    },
    "crazing": {
        "display_name": "Crazing / Network Micro-Cracking",
        "morphology": "Fine, interconnected network of multi-directional micro-fissures (mosaic, alligator skin, or spiderweb pattern) spanning the surface.",
        "possible_causes": [
            "Thermal fatigue shock cycles from rapid water quenching and reheating cycles on work rolls or casting strands.",
            "Hot shortness (liquid metal embrittlement) induced by residual copper/tin tramp elements segregating to austenite grain boundaries during reheating.",
            "Excessive friction or irregular lubrication in continuous casting mold oscillation.",
            "Severe roll chatter and thermal degradation of finishing stand rolls."
        ],
        "preventive_measures": [
            "Control copper, tin, and antimony tramp element concentrations in electric arc / basic oxygen furnace charge.",
            "Control reheat furnace atmosphere and temperature to prevent preferential iron oxidation and sub-scale copper enrichment.",
            "Optimize continuous casting mold flux viscosity and oscillation frequency.",
            "Schedule regular work roll dressing and monitor roll surface temperature."
        ],
        "follow_up_inspections": [
            "Fluorescent dye penetrant inspection (DPI) or high-frequency eddy current testing for crack depth penetration.",
            "High-magnification metallographic sectioning to determine whether fissures are transgranular (fatigue) or intergranular (hot shortness/chemical embrittlement).",
            "Chemical spectroscopy (OES/XRF) to check residual Cu/Sn contents against specification limits."
        ],
        "standard_references": [
            "ASM Handbook Vol 11: Thermal Fatigue and Hot Shortness Failures",
            "EN 10163-1 (General Delivery Conditions - Crack Limitations)"
        ]
    },
    "inclusion": {
        "display_name": "Inclusions / Non-Metallic Entrapment",
        "morphology": "Discrete, high-contrast dark or reflective particulate matter (aluminates, silicates, oxides, or sulfides) embedded in the metallic matrix.",
        "possible_causes": [
            "Refractory erosion or spalling from ladle, tundish, or submerged entry nozzle (SEN).",
            "Secondary re-oxidation of molten steel during pouring from ladle to tundish or tundish to mold.",
            "Slag entrapment in the mold during continuous caster ladle changes or turbulent meniscus flow.",
            "Inadequate deoxidation product flotation time in the secondary metallurgy ladle furnace."
        ],
        "preventive_measures": [
            "Maintain argon gas shrouding on ladle-to-tundish pouring streams to prevent atmospheric re-oxidation.",
            "Upgrade refractory lining materials to high-erosion-resistant alumina-carbon or zirconia compositions.",
            "Optimize calcium wire feeding for liquid aluminate inclusion modification (calcium aluminate fluxing).",
            "Apply electromagnetic braking (EMBR) in the caster mold to stabilize meniscus velocity."
        ],
        "follow_up_inspections": [
            "ASTM E45 Method A (JK micro-inclusion chart rating for Type A sulfides, Type B aluminates, Type C silicates, Type D globular oxides).",
            "Automated SEM-EDS inclusion characterization for elemental footprint and size distribution.",
            "Ultrasonic immersion testing (high frequency) to check for subsurface inclusion clusters."
        ],
        "standard_references": [
            "ASTM E45: Standard Test Methods for Determining Inclusion Content of Steel",
            "ISO 4967: Steel - Determination of Content of Non-Metallic Inclusions",
            "ASM Handbook Vol 11: Clean Steel Metallurgy and Non-Metallic Inclusion Failures"
        ]
    },
    "rolled-in_scale": {
        "display_name": "Rolled-in Scale / Embedded Oxide Flakes",
        "morphology": "Dark, elongated or fish-scale textured oxide patches mechanically pressed into the steel substrate and partially bonded to the matrix.",
        "possible_causes": [
            "Insufficient hydraulic descaling pressure (<15 MPa) or partially blocked descaling nozzles on the roughing train.",
            "Excessive slab reheat time or temperature fostering thick, adherent wüstite (FeO) primary scale.",
            "Roll wear in the early roughing passes creating indentations that trap loose scale.",
            "Delayed descaling pass timing allowing secondary scale crystallization before entry into breakdown mill."
        ],
        "preventive_measures": [
            "Regular maintenance and pressure monitoring of descaling header pumps and spray nozzle patterns.",
            "Optimize furnace combustion stoichiometry (slightly oxidizing, low excess O2) to maintain easily detachable scale.",
            "Clean and re-groove breakdown and roughing stand rolls per scheduled campaigns.",
            "Verify complete scale flushing before slab enters finishing train."
        ],
        "follow_up_inspections": [
            "Cross-sectional metallography to measure embedment depth relative to product nominal thickness.",
            "Surface grinding / dressing assessment in compliance with EN 10163-2 permissible repair depth rules.",
            "Pickling coupon test to verify descalability and surface condition after chemical oxide stripping."
        ],
        "standard_references": [
            "EN 10163-2 Cl 5.2.1: Surface Finish - Embedded Scale and Repair Limits",
            "AISE Steel Industry Defects Manual: Rolled-in Scale Identification"
        ]
    }
}

def get_defect_knowledge(defect_class: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Retrieves the curated domain knowledge for a given defect class name.
    Handles capitalization, whitespace, and hyphens gracefully.
    """
    if not defect_class:
        return None
    
    clean_name = str(defect_class).lower().strip().replace(" ", "_").replace("-", "_")
    for key, data in DEFECT_KNOWLEDGE_BASE.items():
        if key.lower().replace("-", "_") == clean_name:
            return data
    return None

def get_supported_defect_classes() -> List[str]:
    """Returns the list of canonical defect class names supported by the knowledge base."""
    return list(DEFECT_KNOWLEDGE_BASE.keys())
