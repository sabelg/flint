"""A stable design register, independent of the order the buildings are assembled."""
@fieldwise_init
struct Finish(Copyable, ImplicitlyCopyable, Movable):
    var wood:Int
    var floor:Int
    var wall:Int
    var accent:Int
    var sofa:Int
    var curtain:Int
    var paint:Int
    var tile:Int
    var top:Int
    var metal:Int
    var hearth:Int
    var rug:Int

def palette(t:Int) -> Finish:
    # Linen, spruce, terracotta, tarnished brass, midnight, oxblood,
    # sage, cobalt, charcoal, and saddle leather.
    var finishes: List[Finish]=[
        Finish(0x84553F,0xC89F79,0xEDE2D1,0x374F60,0xDDCDBA,0xBFAF99,0x7D5942,0xF1EADB,0xE4DECF,0xB38B51,0x766457,4),
        Finish(0x603E28,0x966749,0xEADFCC,0x9D5E34,0x375A50,0x9F8E71,0x294641,0x99ABA1,0xE4D8BF,0xB98545,0x998774,2),
        Finish(0xA8714A,0xC8A48A,0xF0DDC7,0x9F3922,0xD39671,0xE3D6BE,0x9F523A,0xCC8456,0xE4CEAA,0x5A4537,0xD6B294,3),
        Finish(0x695848,0xC5AA8A,0xE5DFD7,0xAA7931,0xBBB2A5,0x807567,0x766A5F,0xDDD7C8,0x534F49,0xC19557,0xABA399,5),
        Finish(0x563B2D,0x956849,0xDBD6CC,0xE9A750,0x2D414F,0x556570,0x27384B,0x667789,0xDBD7CB,0xC29C59,0x544C47,6),
        Finish(0x693D2B,0xA47552,0xEBDAC0,0x73332E,0xAF8868,0x88463B,0x763E38,0xD6C3A9,0xCEBAA3,0xAD814B,0x8C5B41,0),
        Finish(0xB28962,0xDAB792,0xECE6D3,0x52684E,0xB6B998,0xD6C9AE,0x73826D,0xA8B6A1,0xEEE6D8,0x827362,0xD1C4AC,8),
        Finish(0x875836,0xC8A481,0xEBE5DA,0x345474,0xB9CADA,0x577085,0x526D84,0x7393A7,0xE6E3D8,0xB7B7AF,0xA6A5A0,4),
        Finish(0x463C34,0x9D8974,0xE3DED8,0xA85935,0x64656B,0x807C72,0x393D43,0x4C4D50,0xE8E5DE,0x807E7A,0x5C5959,1),
        Finish(0x805338,0xAD7857,0xEADCC8,0x156466,0xA3613B,0xB59670,0x476465,0xC9AA8A,0x52483A,0xBB905D,0x967255,7)]
    return finishes[t]

def room_key(n:Int) -> Int:
    # Columns choose joinery, furniture arrangement, lighting and gallery hang.
    # Rows coordinate the materials above. Each room occupies one and only one cell.
    var register:List[Int]=[
        215,123,415,311,207,115,407,303,135,103,
        323,218,127,419,315,210,118,410,306,202,
        106,402,222,130,422,318,213,121,413,309,
        205,112,405,301,133,101,321,216,124,416,
        312,208,116,408,304,136,104,324,220,128,
        420,316,211,119,411,307,203,107,403,223,
        131,423,319,214,122,414,310,206,114,406,
        302,134,102,322,217,126,418,314,209,117,
        409,305,201,105,401,221,129,421,317,212,
        120,412,308,204,110,404,224,132,424,320]
    for k in range(len(register)):
        if register[k]==n:
            return k
    return -1

@fieldwise_init
struct Atelier(Copyable, ImplicitlyCopyable, Movable):
    var lounge:Int
    var headboard:Int
    var luminaire:Int
    var objects:Int
    var bedding:Int


def atelier(theme:Int,edition:Int)->Atelier:
    # An individual brief per owner. Its five choices vary independently
    # of the original palette and architectural details. Order follows the
    # room register above, e.g. first entry 215, last entry 320.
    var briefs:List[Int]=[
        13012,35403,44214,21531,50123,23402,32143,10230,41514,51342,
        52331,20132,11420,14503,35241,43324,20013,55104,32214,25323,
        30343,43210,25530,51024,54321,13001,31422,43241,15002,22340,
        22121,45414,13223,31342,24031,51034,43302,10214,55420,32101,
        50401,32312,45004,24310,14532,11213,34521,52440,22032,40144,
        45131,54223,30310,13042,21403,32304,45022,24244,53413,10324,
        20411,35102,14043,43021,52533,12340,25404,33212,40121,54532,
        31542,52030,24014,15121,43334,34510,10002,22143,41303,25220,
        14403,41414,22130,54032,30441,51203,15312,43043,34124,22501,
        24212,15023,53434,41341,31411,55132,12301,20420,35043,44224]
    var brief=briefs[theme*10+edition] if theme>=0 and edition>=0 else 10320
    return Atelier(brief//10000,(brief//1000)%10,(brief//100)%10,(brief//10)%10,brief%10)
