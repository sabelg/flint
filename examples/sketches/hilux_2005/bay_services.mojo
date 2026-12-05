"""Service reservoirs, actuators and their plumbing in the installed engine bay."""
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import box, cylinder, lathe
from flint.sketch import Stage3D
from bay_finishes import Finishes
from powerplant import part, pipe


def add_hydraulics(mut stage: Stage3D, m: Finishes):
    var brakes = stage.find("Brakes")
    part(stage,brakes,"Brake fluid reservoir cap",cylinder(.024,.025,.013,segs=16),
         m.polymer,Vec3(-.423,1.108,.946))
    for i in range(2):
        var dz = Float32(i)*.044
        var dx = Float32(i)*.024
        var line: List[Vec3] = [Vec3(-.446,1.016,.908+dz),Vec3(-.490,1.014,.908+dz),
            Vec3(-.503-dx,.965,.936+dz),Vec3(-.511-dx,.955,1.124),Vec3(-.513-dx,.936,1.156)]
        pipe(stage,brakes,"Master cylinder brake pipe "+String(i+1),line^,.0035,m.bright)

    var pump: List[Vec2] = [Vec2(0,-.034),Vec2(.033,-.034),Vec2(.037,-.026),
        Vec2(.037,.012),Vec2(.043,.015),Vec2(.043,.024),Vec2(.032,.032),Vec2(0,.032)]
    part(stage,brakes,"Brake vacuum pump",lathe(pump,24),m.alloy,Vec3(.087,.839,1.531),Vec3(90,0,0))
    var vacuum: List[Vec3] = [Vec3(.107,.862,1.533),Vec3(.122,.947,1.498),
        Vec3(.131,1.013,1.089),Vec3(.091,1.076,.975),Vec3(-.088,1.088,.913),
        Vec3(-.313,1.090,.896),Vec3(-.377,1.064,.869)]
    pipe(stage,brakes,"Brake booster vacuum hose",vacuum^,.009,m.rubber)
    part(stage,brakes,"Brake booster check valve",cylinder(.014,.012,.027,segs=12),
         m.polymer,Vec3(-.377,1.064,.866),Vec3(90,0,0))

    var drive = stage.find("Driveline")
    part(stage,drive,"Clutch master cylinder",cylinder(.025,.018,.115),
         m.alloy,Vec3(-.28,1.026,.988),Vec3(90,0,0))
    part(stage,drive,"Clutch fluid reservoir",cylinder(.028,.036,.060),
         m.ivory,Vec3(-.28,1.073,.996))
    part(stage,drive,"Clutch fluid reservoir cap",cylinder(.037,.037,.012,segs=16),
         m.polymer,Vec3(-.28,1.108,.996))
    part(stage,drive,"Clutch slave cylinder",cylinder(.021,.025,.083),
         m.alloy,Vec3(-.176,.696,.820),Vec3(90,0,0))
    part(stage,drive,"Clutch slave pushrod",cylinder(.007,.007,.048),
         m.bright,Vec3(-.176,.696,.881),Vec3(90,0,0))
    var fluid: List[Vec3] = [Vec3(-.28,1.026,1.044),Vec3(-.317,1.015,1.05),
        Vec3(-.32,.877,.981),Vec3(-.296,.783,.857),Vec3(-.196,.749,.808),Vec3(-.176,.717,.808)]
    pipe(stage,drive,"Clutch hydraulic line",fluid^,.005,m.iron)


def add_steering_hydraulics(mut stage: Stage3D, m: Finishes):
    var group = stage.find("Steering")
    var bottle: List[Vec2] = [Vec2(0,-.059),Vec2(.039,-.059),Vec2(.044,-.050),
        Vec2(.046,.018),Vec2(.048,.024),Vec2(.046,.032),Vec2(.028,.041),Vec2(.028,.051),Vec2(0,.051)]
    part(stage,group,"Power steering fluid reservoir",lathe(bottle,24),m.polymer,Vec3(-.421,1.028,1.220))
    part(stage,group,"Power steering reservoir cap",cylinder(.031,.032,.017,segs=16),
         m.polymer,Vec3(-.421,1.087,1.220))
    part(stage,group,"Power steering reservoir bracket",box(.101,.012,.065,bevel=.004),
         m.iron,Vec3(-.448,.966,1.220))
    part(stage,group,"Power steering vane pump",cylinder(.043,.047,.085,segs=18),
         m.alloy,Vec3(-.109,.863,1.552),Vec3(90,0,0))
    var feed: List[Vec3] = [Vec3(-.421,.972,1.22),Vec3(-.402,.916,1.266),
        Vec3(-.321,.901,1.481),Vec3(-.195,.884,1.561),Vec3(-.145,.873,1.551)]
    pipe(stage,group,"Power steering suction hose",feed^,.012,m.rubber)
    var pressure: List[Vec3] = [Vec3(-.115,.829,1.55),Vec3(-.148,.800,1.595),
        Vec3(-.281,.755,1.591),Vec3(-.306,.565,1.461),Vec3(-.241,.471,1.3725)]
    pipe(stage,group,"Power steering pressure line",pressure^,.008,m.rubber)
    var back: List[Vec3] = [Vec3(-.205,.470,1.3725),Vec3(-.310,.504,1.345),
        Vec3(-.365,.694,1.314),Vec3(-.385,.897,1.249),Vec3(-.401,.987,1.221)]
    pipe(stage,group,"Power steering return hose",back^,.009,m.rubber)


def add_services(mut stage: Stage3D, m: Finishes):
    add_hydraulics(stage,m)
    add_steering_hydraulics(stage,m)
    var body = stage.find("Bodywork")
    part(stage,body,"Windscreen washer reservoir",box(.118,.167,.130,bevel=.026),
         m.ivory,Vec3(.525,.905,2.007))
    var filler: List[Vec3] = [Vec3(.529,.977,2.014),Vec3(.528,1.001,2.013),
        Vec3(.504,1.038,1.995),Vec3(.500,1.070,1.990)]
    pipe(stage,body,"Washer filler neck",filler^,.023,m.ivory)
    part(stage,body,"Washer filler cap",cylinder(.031,.032,.012,segs=20),
         m.polymer,Vec3(.500,1.074,1.990))
    part(stage,body,"Windscreen washer pump",cylinder(.014,.015,.060,segs=16),
         m.polymer,Vec3(.466,.883,2.025))
    var washer: List[Vec3] = [Vec3(.466,.90,2.025),Vec3(.452,.944,1.979),
        Vec3(.609,.999,1.906),Vec3(.636,1.043,1.704),Vec3(.643,1.069,1.384),Vec3(.621,1.145,.971)]
    pipe(stage,body,"Windscreen washer hose",washer^,.004,m.rubber)

    var cooling = stage.find("Cooling")
    part(stage,cooling,"Thermostat housing",cylinder(.040,.032,.059,segs=20),
         m.alloy,Vec3(-.042,.899,1.681),Vec3(0,0,-58))
    part(stage,cooling,"Cylinder head water outlet",cylinder(.034,.027,.060,segs=20),
         m.alloy,Vec3(.096,1.085,1.533),Vec3(76,16,0))
    var overflow: List[Vec3] = [Vec3(.206,1.153,2.016),Vec3(.277,1.146,2.003),
        Vec3(.355,1.104,1.985),Vec3(.430,1.082,1.926),Vec3(.515,1.085,1.826)]
    pipe(stage,cooling,"Radiator overflow hose",overflow^,.005,m.rubber)
    var climate = stage.find("Climate")
    var heater: List[Vec3] = [Vec3(.069,1.054,.493),Vec3(.063,1.047,.734),
        Vec3(.038,1.014,.947),Vec3(-.067,.993,1.012),Vec3(-.093,.964,1.098)]
    pipe(stage,climate,"Heater return hose",heater^,.013,m.rubber)
