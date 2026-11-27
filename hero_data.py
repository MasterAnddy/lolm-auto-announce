"""Wild Rift 国际服简体中文与腾讯国服简体中文英雄词库。

英雄范围来自 Wild Rift 官方英雄页（140 名）；显示名来自 Riot Data Dragon
16.13.1 的 zh_MY 国际服简体中文本地化。腾讯国服名称来自同版本 zh_CN
的 ``title`` 字段。两套名称共享稳定英雄 ID，但按照用户选择独立匹配和显示。
"""

CHAMPION_TSV = """
Alistar|亚历斯塔
Ezreal|伊泽瑞尔
Irelia|伊瑞莉雅
Evelynn|伊芙琳
Kalista|克黎思妲
Kayle|凯尔
Caitlyn|凯特琳
Kennen|凯能
Kaisa|凯莎
Xayah|刹雅
Galio|加里欧
Nunu|努努和威朗普
Zed|劫
Khazix|卡力斯
KSante|卡桑帝
Katarina|卡特莲娜
Karma|卡玛
Kassadin|卡萨丁
Camille|卡蜜儿
Aatrox|厄萨斯
Gragas|古拉格斯
Skarner|史加纳
Smolder|烟炎
Jinx|吉茵珂丝
Gnar|呐儿
JarvanIV|嘉文四世
Twitch|图奇
Akshan|埃可尚
Taliyah|塔莉雅
Talon|塔隆
Nocturne|夜曲
Nidalee|奈德丽
Orianna|奥莉安娜
MissFortune|好运姐
Senna|姗娜
Velkoz|威寇兹
Nami|娜米
Zeri|婕莉
Annie|安妮
Ambessa|安蓓萨
KogMaw|寇格魔
Yunara|尤娜拉
Tristana|崔丝塔娜
Bard|巴德
Brand|布兰德
Braum|布郎姆
Blitzcrank|布里茨
Ziggs|希格斯
Shyvana|希瓦娜
Sivir|希维尔
Corki|库奇
Volibear|弗力贝尔
Vladimir|弗拉迪米尔
MonkeyKing|悟空
Yuumi|悠咪
Kayn|慨影
Shen|慎
Lux|拉克丝
Rammus|拉姆斯
Teemo|提摩
Swain|斯温
MasterYi|易大师
Syndra|星朵拉
LeeSin|李星
Jayce|杰西
Zyra|枷萝
Zoe|柔依
Mel|梅尔
Zilean|极灵
Olaf|欧拉夫
Aurora|极光
Vayne|汎
Warwick|沃维克
Varus|法洛士
Poppy|波比
Tryndamere|泰达米尔
Pyke|派克
Nilah|淣菈
Heimerdinger|汉默丁格
Pantheon|潘森
Urgot|乌尔加特
Samira|煞蜜拉
Jhin|烬
Yone|犽凝
Yasuo|犽宿
Janna|珍娜
Seraphine|瑟菈纷
Thresh|瑟雷西
Ryze|雷兹
Milio|米里欧
Nautilus|纳帝鲁斯
Nasus|纳瑟斯
Sona|索娜
Soraka|索拉卡
Viktor|维克特
Viego|维尔戈
Veigar|维迦
AurelionSol|翱锐龙兽
Ekko|艾克
Ashe|艾希
Maokai|茂凯
Lillia|莉莉亚
Fiora|菲欧拉
Vi|菲艾
Graves|葛雷夫
DrMundo|蒙多医生
Garen|盖伦
Vex|薇可丝
Rumble|蓝宝
Norra|诺拉
Fiddlesticks|费德提克
Jax|贾克斯
Sion|赛恩
Sett|赛特
Hecarim|赫克林
XinZhao|赵信
Lucian|路西恩
Singed|辛吉德
TwistedFate|逆命
Draven|达瑞文
Darius|达瑞斯
Ornn|鄂尔
Rell|锐儿
Rakan|锐空
Kindred|镜爪
Gwen|关
Akali|阿卡莉
Amumu|阿姆姆
Ahri|阿璃
Renekton|雷尼克顿
Leona|雷欧娜
Riven|雷玟
Rengar|雷葛尔
Lulu|露璐
Fizz|飞斯
Morgana|魔甘娜
Mordekaiser|魔斗凯萨
Lissandra|丽珊卓
Malphite|墨菲特
Diana|黛安娜
"""

# Riot Data Dragon 16.13.1 zh_CN 的英雄本名（title 字段）。Norra 为手游原创英雄。
CN_TSV = """
Alistar|阿利斯塔
Ezreal|伊泽瑞尔
Irelia|艾瑞莉娅
Evelynn|伊芙琳
Kalista|卡莉丝塔
Kayle|凯尔
Caitlyn|凯特琳
Kennen|凯南
Kaisa|卡莎
Xayah|霞
Galio|加里奥
Nunu|努努和威朗普
Zed|劫
Khazix|卡兹克
KSante|奎桑提
Katarina|卡特琳娜
Karma|卡尔玛
Kassadin|卡萨丁
Camille|卡蜜尔
Aatrox|亚托克斯
Gragas|古拉加斯
Skarner|斯卡纳
Smolder|斯莫德
Jinx|金克丝
Gnar|纳尔
JarvanIV|嘉文四世
Twitch|图奇
Akshan|阿克尚
Taliyah|塔莉垭
Talon|泰隆
Nocturne|魔腾
Nidalee|奈德丽
Orianna|奥莉安娜
MissFortune|厄运小姐
Senna|赛娜
Velkoz|维克兹
Nami|娜美
Zeri|泽丽
Annie|安妮
Ambessa|安蓓萨
KogMaw|克格莫
Yunara|芸阿娜
Tristana|崔丝塔娜
Bard|巴德
Brand|布兰德
Braum|布隆
Blitzcrank|布里茨
Ziggs|吉格斯
Shyvana|希瓦娜
Sivir|希维尔
Corki|库奇
Volibear|沃利贝尔
Vladimir|弗拉基米尔
MonkeyKing|孙悟空
Yuumi|悠米
Kayn|凯隐
Shen|慎
Lux|拉克丝
Rammus|拉莫斯
Teemo|提莫
Swain|斯维因
MasterYi|易
Syndra|辛德拉
LeeSin|李青
Jayce|杰斯
Zyra|婕拉
Zoe|佐伊
Mel|梅尔
Zilean|基兰
Olaf|奥拉夫
Aurora|阿萝拉
Vayne|薇恩
Warwick|沃里克
Varus|韦鲁斯
Poppy|波比
Tryndamere|泰达米尔
Pyke|派克
Nilah|尼菈
Heimerdinger|黑默丁格
Pantheon|潘森
Urgot|厄加特
Samira|莎弥拉
Jhin|烬
Yone|永恩
Yasuo|亚索
Janna|迦娜
Seraphine|萨勒芬妮
Thresh|锤石
Ryze|瑞兹
Milio|米利欧
Nautilus|诺提勒斯
Nasus|内瑟斯
Sona|娑娜
Soraka|索拉卡
Viktor|维克托
Viego|佛耶戈
Veigar|维迦
AurelionSol|奥瑞利安·索尔
Ekko|艾克
Ashe|艾希
Maokai|茂凯
Lillia|莉莉娅
Fiora|菲奥娜
Vi|蔚
Graves|格雷福斯
DrMundo|蒙多医生
Garen|盖伦
Vex|薇古丝
Rumble|兰博
Norra|诺拉
Fiddlesticks|费德提克
Jax|贾克斯
Sion|赛恩
Sett|瑟提
Hecarim|赫卡里姆
XinZhao|赵信
Lucian|卢锡安
Singed|辛吉德
TwistedFate|崔斯特
Draven|德莱文
Darius|德莱厄斯
Ornn|奥恩
Rell|芮尔
Rakan|洛
Kindred|千珏
Gwen|格温
Akali|阿卡丽
Amumu|阿木木
Ahri|阿狸
Renekton|雷克顿
Leona|蕾欧娜
Riven|锐雯
Rengar|雷恩加尔
Lulu|璐璐
Fizz|菲兹
Morgana|莫甘娜
Mordekaiser|莫德凯撒
Lissandra|丽桑卓
Malphite|墨菲特
Diana|黛安娜
"""

# Riot Data Dragon 16.13.1 的日文与繁体中文名称。Norra 是 Wild Rift
# 独有英雄，不在 PC Data Dragon 中，因此使用 Wild Rift 的本地化写法补齐。
JA_TW_TSV = """
Alistar|アリスター|亞歷斯塔
Ezreal|エズリアル|伊澤瑞爾
Irelia|イレリア|伊瑞莉雅
Evelynn|イブリン|伊芙琳
Kalista|カリスタ|克黎思妲
Kayle|ケイル|凱爾
Caitlyn|ケイトリン|凱特琳
Kennen|ケネン|凱能
Kaisa|カイ＝サ|凱莎
Xayah|ザヤ|剎雅
Galio|ガリオ|加里歐
Nunu|ヌヌ＆ウィルンプ|努努和威朗普
Zed|ゼド|劫
Khazix|カ＝ジックス|卡力斯
KSante|カ・サンテ|卡桑帝
Katarina|カタリナ|卡特蓮娜
Karma|カルマ|卡瑪
Kassadin|カサディン|卡薩丁
Camille|カミール|卡蜜兒
Aatrox|エイトロックス|厄薩斯
Gragas|グラガス|古拉格斯
Skarner|スカーナー|史加納
Smolder|スモルダー|史矛德
Jinx|ジンクス|吉茵珂絲
Gnar|ナー|吶兒
JarvanIV|ジャーヴァンⅣ|嘉文四世
Twitch|トゥイッチ|圖奇
Akshan|アクシャン|埃可尚
Taliyah|タリヤ|塔莉雅
Talon|タロン|塔隆
Nocturne|ノクターン|夜曲
Nidalee|ニダリー|奈德麗
Orianna|オリアナ|奧莉安娜
MissFortune|ミス・フォーチュン|好運姐
Senna|セナ|姍娜
Velkoz|ヴェル＝コズ|威寇茲
Nami|ナミ|娜米
Zeri|ゼリ|婕莉
Annie|アニー|安妮
Ambessa|アンベッサ|安比薩
KogMaw|コグ＝マウ|寇格魔
Yunara|ユナラ|尤娜拉
Tristana|トリスターナ|崔絲塔娜
Bard|バード|巴德
Brand|ブランド|布蘭德
Braum|ブラウム|布郎姆
Blitzcrank|ブリッツクランク|布里茨
Ziggs|ジグス|希格斯
Shyvana|シヴァーナ|希瓦娜
Sivir|シヴィア|希維爾
Corki|コーキ|庫奇
Volibear|ボリベア|弗力貝爾
Vladimir|ブラッドミア|弗拉迪米爾
MonkeyKing|ウーコン|悟空
Yuumi|ユーミ|悠咪
Kayn|ケイン|慨影
Shen|シェン|慎
Lux|ラックス|拉克絲
Rammus|ラムス|拉姆斯
Teemo|ティーモ|提摩
Swain|スウェイン|斯溫
MasterYi|マスター・イー|易大師
Syndra|シンドラ|星朵拉
LeeSin|リー・シン|李星
Jayce|ジェイス|杰西
Zyra|ザイラ|枷蘿
Zoe|ゾーイ|柔依
Mel|メル|梅爾
Zilean|ジリアン|極靈
Olaf|オラフ|歐拉夫
Aurora|オーロラ|歐羅拉
Vayne|ヴェイン|汎
Warwick|ワーウィック|沃維克
Varus|ヴァルス|法洛士
Poppy|ポッピー|波比
Tryndamere|トリンダメア|泰達米爾
Pyke|パイク|派克
Nilah|ニーラ|淣菈
Heimerdinger|ハイマーディンガー|漢默丁格
Pantheon|パンテオン|潘森
Urgot|アーゴット|烏爾加特
Samira|サミーラ|煞蜜拉
Jhin|ジン|燼
Yone|ヨネ|犽凝
Yasuo|ヤスオ|犽宿
Janna|ジャンナ|珍娜
Seraphine|セラフィーン|瑟菈紛
Thresh|スレッシュ|瑟雷西
Ryze|ライズ|雷茲
Milio|ミリオ|米里歐
Nautilus|ノーチラス|納帝魯斯
Nasus|ナサス|納瑟斯
Sona|ソナ|索娜
Soraka|ソラカ|索拉卡
Viktor|ビクター|維克特
Viego|ヴィエゴ|維爾戈
Veigar|ベイガー|維迦
AurelionSol|オレリオン・ソル|翱銳龍獸
Ekko|エコー|艾克
Ashe|アッシュ|艾希
Maokai|マオカイ|茂凱
Lillia|リリア|莉莉亞
Fiora|フィオラ|菲歐拉
Vi|ヴァイ|菲艾
Graves|グレイブス|葛雷夫
DrMundo|ドクター・ムンド|蒙多醫生
Garen|ガレン|蓋倫
Vex|ヴェックス|薇可絲
Rumble|ランブル|藍寶
Norra|ノラ|諾拉
Fiddlesticks|フィドルスティックス|費德提克
Jax|ジャックス|賈克斯
Sion|サイオン|賽恩
Sett|セト|賽特
Hecarim|ヘカリム|赫克林
XinZhao|シン・ジャオ|趙信
Lucian|ルシアン|路西恩
Singed|シンジド|辛吉德
TwistedFate|ツイステッド・フェイト|逆命
Draven|ドレイヴン|達瑞文
Darius|ダリウス|達瑞斯
Ornn|オーン|鄂爾
Rell|レル|銳兒
Rakan|ラカン|銳空
Kindred|キンドレッド|鏡爪
Gwen|グウェン|關
Akali|アカリ|阿卡莉
Amumu|アムム|阿姆姆
Ahri|アーリ|阿璃
Renekton|レネクトン|雷尼克頓
Leona|レオナ|雷歐娜
Riven|リヴェン|雷玟
Rengar|レンガー|雷葛爾
Lulu|ルル|露璐
Fizz|フィズ|飛斯
Morgana|モルガナ|魔甘娜
Mordekaiser|モルデカイザー|魔鬥凱薩
Lissandra|リサンドラ|麗珊卓
Malphite|マルファイト|墨菲特
Diana|ダイアナ|黛安娜
"""

# 皮肤名和 Windows OCR 常见错字；仅用于匹配，不用于显示。
CUSTOM = {
    "Renekton": ["灭世焦土"],
    "Yone": ["伢凝", "降魔者", "魔者伢凝"],
    "Lulu": ["璐樹", "驯龙高手"],
    "Mel": ["告白旋律"],
    "Garen": ["圣狮战神"],
    "Warwick": ["古神沃维克"],
    "Lux": ["星辰绮梦", "星辰练梦", "星辰绣梦", "星辰练梦显"],
    "Senna": ["通灵侦探"],
    "Seraphine": ["瑟拉纷", "瑟莅纷", "恋雪盈春", "雪盈春"],
    "Teemo": ["蜂摩小太郎", "蜂蜜小太郎", "蜂座小太郎"],
    "Ryze": ["雷玄", "霍兹", "雹兹"],
    "Vayne": ["氵凡"],
    "Aurora": ["阿罗拉"],
    "MonkeyKing": ["悟空"],
    "MasterYi": ["易大师"],
    "AurelionSol": ["奥瑞利安索尔"],
    "Skarner": ["斯卡納", "水晶先鋒", "水晶先锋", "蝎子", "蠍子"],
    "Orianna": ["发条"],
    "KogMaw": ["大嘴"],
    "LeeSin": ["瞎子"],
    "Khazix": ["螳螂"],
    "Norra": ["ノーラ"],
    "XinZhao": ["德邦总管"],
    "Fiddlesticks": ["稻草人"],
}

# Data Dragon 的稳定英雄 ID 与游戏中显示的英文名不完全相同。
# 稳定 ID 继续用于头像文件和倒计时键；这里的名称只用于 OCR 与界面显示。
ENGLISH_DISPLAY = {
    "Nunu": "Nunu & Willump",
    "Kaisa": "Kai'Sa",
    "Khazix": "Kha'Zix",
    "KSante": "K'Sante",
    "JarvanIV": "Jarvan IV",
    "MissFortune": "Miss Fortune",
    "KogMaw": "Kog'Maw",
    "MonkeyKing": "Wukong",
    "MasterYi": "Master Yi",
    "LeeSin": "Lee Sin",
    "AurelionSol": "Aurelion Sol",
    "DrMundo": "Dr. Mundo",
    "XinZhao": "Xin Zhao",
    "TwistedFate": "Twisted Fate",
    "Velkoz": "Vel'Koz",
    "RekSai": "Rek'Sai",
}


# 界面语言使用的稳定键。旧版 ``zh-Hans`` 明确定义为国际服简体，
# 新增 ``zh-CN`` 表示腾讯国服简体；二者共用同一个 Paddle 中文模型，
# 但英雄正式名、OCR 候选词和最终显示名称彼此独立。
INTERNATIONAL_SIMPLIFIED = "zh-Hans"
TENCENT_SIMPLIFIED = "zh-CN"


def hero_display_name(hero: dict, language: str = INTERNATIONAL_SIMPLIFIED) -> str:
    """返回所选游戏版本/语言的正式显示名。"""
    if language == TENCENT_SIMPLIFIED:
        return str(hero.get("cn_chinese") or hero.get("chinese") or hero["english"])
    if language == "zh-Hant":
        return str(hero.get("traditional_chinese") or hero.get("chinese") or hero["english"])
    if language == "ja":
        return str(hero.get("japanese") or hero.get("english_name") or hero["english"])
    if language == "en":
        return str(hero.get("english_name") or hero["english"])
    return str(hero.get("chinese") or hero["english"])


def hero_recognition_aliases(hero: dict, language: str | None = None) -> list[str]:
    """返回当前语言的 OCR 候选；``None`` 仅用于兼容旧的全语言调用。"""
    if language == TENCENT_SIMPLIFIED:
        primary = [hero.get("cn_chinese", "")]
    elif language == INTERNATIONAL_SIMPLIFIED:
        primary = [hero.get("chinese", "")]
    elif language == "zh-Hant":
        primary = [hero.get("traditional_chinese", "")]
    elif language == "ja":
        primary = [hero.get("japanese", "")]
    elif language == "en":
        primary = [hero.get("english_name", hero["english"]), hero["english"]]
    else:
        primary = [
            *hero.get("aliases", ()),
            hero.get("english_name", hero["english"]),
            hero["english"],
        ]

    # CUSTOM 是皮肤名、昵称和 OCR 常见错字，只用于纠错，不决定显示语言。
    primary.extend(CUSTOM.get(hero["english"], ()))
    return [str(value) for value in dict.fromkeys(primary) if value]


def hero_by_id(english_id: str) -> dict | None:
    return next((hero for hero in champions() if hero["english"] == english_id), None)


def champions():
    cn_names = dict(line.split("|", 1) for line in CN_TSV.strip().splitlines())
    locale_names = {
        english: (japanese, traditional)
        for english, japanese, traditional in (
            line.split("|", 2) for line in JA_TW_TSV.strip().splitlines()
        )
    }
    items = []
    for line in CHAMPION_TSV.strip().splitlines():
        english, chinese = line.split("|", 1)
        cn_chinese = cn_names[english]
        japanese, traditional_chinese = locale_names[english]
        aliases = [
            chinese, cn_chinese, traditional_chinese, japanese,
            *CUSTOM.get(english, []),
        ]
        items.append({
            "english": english,
            "english_name": ENGLISH_DISPLAY.get(english, english),
            "chinese": chinese,
            "cn_chinese": cn_chinese,
            "traditional_chinese": traditional_chinese,
            "japanese": japanese,
            "aliases": list(dict.fromkeys(aliases)),
        })
    return items
