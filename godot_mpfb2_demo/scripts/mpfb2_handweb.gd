extends Node3D

const FPS := 30.0
const ROOT_Y_OFFSET := 0.86

# Multi-angle shot playlist: [clip_idx, cam_mode, duration_s, start_u, end_u, cam_label]
# cam_mode: 0 = 3/4 Studio, 1 = Tight Hand Close-Up Orbit, 2 = Top-Down Obstacle & Wrap
var shot_plan: Array = [
	[0, 0, 2.8, 0.0, 1.0, "CAM 1: 3/4 STUDIO VIEW"],
	[1, 0, 3.0, 0.0, 1.0, "CAM 1: 3/4 STUDIO VIEW"],
	[1, 1, 3.6, 0.35, 1.0, "CAM 2: HAND CLOSE-UP (ORBIT)"],
	[1, 2, 2.8, 0.0, 1.0, "CAM 3: TOP-DOWN OBSTACLE & WRAP"],
	[2, 0, 2.8, 0.0, 1.0, "CAM 1: 3/4 STUDIO VIEW"],
	[2, 1, 3.4, 0.35, 1.0, "CAM 2: HAND CLOSE-UP (ORBIT)"],
	[4, 0, 2.8, 0.0, 1.0, "CAM 1: 3/4 STUDIO VIEW"],
	[4, 1, 3.4, 0.35, 1.0, "CAM 2: HAND CLOSE-UP (ORBIT)"],
	[5, 1, 3.4, 0.35, 1.0, "CAM 2: HAND CLOSE-UP (ORBIT)"],
]
var shot_idx := 0
var shot_time := 0.0

var data: Dictionary = {}
var clips: Array = []

var skel: Skeleton3D = null
var bone_map: Dictionary = {}

# Live 84-point Hand-Web Contact Net visualization (tiny spheres on inner palm & finger pads)
var web_nodes: Array = []
var web_idle_mat: StandardMaterial3D = null
var web_hit_mat: StandardMaterial3D = null
var web_fail_mat: StandardMaterial3D = null

var obs_node: MeshInstance3D = null
var prop_nodes: Array = []  # 6 diverse 3D props
var cam: Camera3D = null

var lbl_title: Label = null
var lbl_phase: Label = null
var lbl_metrics: Label = null
var lbl_bench: Label = null
var badge_panel: PanelContainer = null


func _find_skeleton(node: Node) -> Skeleton3D:
	if node is Skeleton3D:
		return node
	for c in node.get_children():
		var s := _find_skeleton(c)
		if s != null:
			return s
	return null


func _v3(a: Array) -> Vector3:
	return Vector3(float(a[0]), float(a[1]), float(a[2]))


func _q4(a: Array) -> Quaternion:
	return Quaternion(float(a[0]), float(a[1]), float(a[2]), float(a[3])).normalized()


func _ready() -> void:
	_setup_environment()
	_setup_table_and_six_props()
	_load_mpfb2_character()
	_setup_handweb_overlay()
	_build_hud()
	_load_trajectories()
	if clips.size() > 0:
		_apply_shot(0, 0.0)


func _setup_environment() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.07, 0.09, 0.13)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.76, 0.82, 0.92)
	env.ambient_light_energy = 0.45
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.ssao_enabled = true

	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var key := DirectionalLight3D.new()
	key.light_color = Color(1.0, 0.96, 0.91)
	key.light_energy = 1.05
	key.shadow_enabled = true
	key.shadow_blur = 2.0
	key.rotation_degrees = Vector3(-42.0, -35.0, 0.0)
	add_child(key)

	var rim := DirectionalLight3D.new()
	rim.light_color = Color(0.62, 0.82, 1.0)
	rim.light_energy = 0.72
	rim.rotation_degrees = Vector3(-25.0, 145.0, 0.0)
	add_child(rim)

	var floor_mi := MeshInstance3D.new()
	var fm := PlaneMesh.new()
	fm.size = Vector2(8.0, 8.0)
	floor_mi.mesh = fm
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(0.09, 0.11, 0.15)
	fmat.roughness = 0.85
	floor_mi.material_override = fmat
	add_child(floor_mi)

	# 3/4 studio framing showing head, unlocked torso, real 15-bone right hand, obstacle & prop
	cam = Camera3D.new()
	cam.fov = 36.0
	cam.position = Vector3(-0.88, 1.48, 1.24)
	add_child(cam)
	cam.look_at(Vector3(-0.08, 1.08, 0.22), Vector3.UP)


func _setup_table_and_six_props() -> void:
	var table_y := 0.88
	var top_thick := 0.036

	var table_mat := StandardMaterial3D.new()
	table_mat.albedo_color = Color(0.22, 0.17, 0.13)
	table_mat.roughness = 0.55

	var top := MeshInstance3D.new()
	var tbox := BoxMesh.new()
	tbox.size = Vector3(1.12, top_thick, 0.64)
	top.mesh = tbox
	top.material_override = table_mat
	top.position = Vector3(-0.10, table_y - top_thick * 0.5, 0.36)
	add_child(top)

	var leg_mat := StandardMaterial3D.new()
	leg_mat.albedo_color = Color(0.14, 0.15, 0.18)
	leg_mat.metallic = 0.6
	leg_mat.roughness = 0.4
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			var leg := MeshInstance3D.new()
			var lm := CylinderMesh.new()
			lm.top_radius = 0.018
			lm.bottom_radius = 0.015
			lm.height = table_y - top_thick
			leg.mesh = lm
			leg.material_override = leg_mat
			leg.position = Vector3(-0.10 + sx * 0.48, (table_y - top_thick) * 0.5, 0.36 + sz * 0.25)
			add_child(leg)

	# Translucent red obstacle barrier
	obs_node = MeshInstance3D.new()
	obs_node.mesh = BoxMesh.new()
	var obs_mat := StandardMaterial3D.new()
	obs_mat.albedo_color = Color(0.95, 0.18, 0.22, 0.42)
	obs_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	obs_mat.emission_enabled = true
	obs_mat.emission = Color(0.95, 0.12, 0.16)
	obs_mat.emission_energy_multiplier = 0.6
	obs_mat.roughness = 0.15
	obs_node.material_override = obs_mat
	add_child(obs_node)

	# 0: Ceramic Coffee Mug (cobalt body + espresso + C-handle)
	var mug := Node3D.new()
	var mug_mat := StandardMaterial3D.new()
	mug_mat.albedo_color = Color(0.16, 0.42, 0.80)
	mug_mat.roughness = 0.22
	var mb := MeshInstance3D.new()
	var mc := CylinderMesh.new()
	mc.top_radius = 0.040
	mc.bottom_radius = 0.039
	mc.height = 0.102
	mb.mesh = mc
	mb.material_override = mug_mat
	mug.add_child(mb)
	var mh := MeshInstance3D.new()
	var mt := TorusMesh.new()
	mt.inner_radius = 0.020
	mt.outer_radius = 0.035
	mh.mesh = mt
	mh.material_override = mug_mat
	mh.rotation_degrees = Vector3(90.0, 0.0, 0.0)
	mh.position = Vector3(-0.042, 0.0, 0.0)
	mug.add_child(mh)
	add_child(mug)

	# 1: Water Bottle (body + tapered neck + cap)
	var bottle := Node3D.new()
	var bot_mat := StandardMaterial3D.new()
	bot_mat.albedo_color = Color(0.20, 0.68, 0.85, 0.85)
	bot_mat.roughness = 0.16
	bot_mat.metallic = 0.12
	var bb := MeshInstance3D.new()
	var bc := CylinderMesh.new()
	bc.top_radius = 0.035
	bc.bottom_radius = 0.035
	bc.height = 0.138
	bb.mesh = bc
	bb.material_override = bot_mat
	bb.position = Vector3(0.0, -0.022, 0.0)
	bottle.add_child(bb)
	var bn := MeshInstance3D.new()
	var bnc := CylinderMesh.new()
	bnc.top_radius = 0.017
	bnc.bottom_radius = 0.024
	bnc.height = 0.062
	bn.mesh = bnc
	bn.material_override = bot_mat
	bn.position = Vector3(0.0, 0.062, 0.0)
	bottle.add_child(bn)
	add_child(bottle)

	# 2: Claw Hammer (wood handle + steel head)
	var hammer := Node3D.new()
	var hw_mat := StandardMaterial3D.new()
	hw_mat.albedo_color = Color(0.68, 0.48, 0.28)
	hw_mat.roughness = 0.55
	var hs_mat := StandardMaterial3D.new()
	hs_mat.albedo_color = Color(0.62, 0.66, 0.72)
	hs_mat.metallic = 0.85
	hs_mat.roughness = 0.25
	var h_cyl := MeshInstance3D.new()
	var hcm := CylinderMesh.new()
	hcm.top_radius = 0.018
	hcm.bottom_radius = 0.018
	hcm.height = 0.212
	h_cyl.mesh = hcm
	h_cyl.material_override = hw_mat
	hammer.add_child(h_cyl)
	var h_head := MeshInstance3D.new()
	var hhm := BoxMesh.new()
	hhm.size = Vector3(0.116, 0.036, 0.036)
	h_head.mesh = hhm
	h_head.material_override = hs_mat
	h_head.position = Vector3(0.0, 0.088, 0.0)
	hammer.add_child(h_head)
	add_child(hammer)

	# 3: Ceramic Bowl (terracotta wide bowl)
	var bowl := MeshInstance3D.new()
	var bwl_m := CylinderMesh.new()
	bwl_m.top_radius = 0.064
	bwl_m.bottom_radius = 0.044
	bwl_m.height = 0.072
	bowl.mesh = bwl_m
	var bwl_mat := StandardMaterial3D.new()
	bwl_mat.albedo_color = Color(0.80, 0.42, 0.28)
	bwl_mat.roughness = 0.30
	bowl.material_override = bwl_mat
	add_child(bowl)

	# 4: Rounded Block (sage ceramic)
	var blk := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(0.078, 0.098, 0.078)
	blk.mesh = bm
	var blk_mat := StandardMaterial3D.new()
	blk_mat.albedo_color = Color(0.22, 0.68, 0.56)
	blk_mat.roughness = 0.32
	blk.material_override = blk_mat
	add_child(blk)

	# 5: Brushed Copper Orb
	var orb := MeshInstance3D.new()
	var om := SphereMesh.new()
	om.radius = 0.046
	om.height = 0.092
	orb.mesh = om
	var orb_mat := StandardMaterial3D.new()
	orb_mat.albedo_color = Color(0.86, 0.56, 0.28)
	orb_mat.metallic = 0.72
	orb_mat.roughness = 0.26
	orb.material_override = orb_mat
	add_child(orb)

	prop_nodes = [mug, bottle, hammer, bowl, blk, orb]


func _load_mpfb2_character() -> void:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var glb_path := ProjectSettings.globalize_path("res://assets/mpfb2_stock.glb")
	if doc.append_from_file(glb_path, state) != OK:
		push_error("Failed to load mpfb2_stock.glb")
		return
	var root := doc.generate_scene(state)
	root.position = Vector3(0.0, ROOT_Y_OFFSET, 0.0)
	add_child(root)
	skel = _find_skeleton(root)
	if skel == null:
		push_error("No Skeleton3D found")
		return
	for i in range(skel.get_bone_count()):
		bone_map[skel.get_bone_name(i)] = i


func _setup_handweb_overlay() -> void:
	web_idle_mat = StandardMaterial3D.new()
	web_idle_mat.albedo_color = Color(0.25, 0.78, 0.98, 0.65)
	web_idle_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	web_idle_mat.emission_enabled = true
	web_idle_mat.emission = Color(0.20, 0.72, 0.95)
	web_idle_mat.emission_energy_multiplier = 0.55

	web_hit_mat = StandardMaterial3D.new()
	web_hit_mat.albedo_color = Color(0.18, 0.96, 0.56)
	web_hit_mat.emission_enabled = true
	web_hit_mat.emission = Color(0.15, 0.92, 0.50)
	web_hit_mat.emission_energy_multiplier = 1.25

	web_fail_mat = StandardMaterial3D.new()
	web_fail_mat.albedo_color = Color(0.98, 0.34, 0.26)
	web_fail_mat.emission_enabled = true
	web_fail_mat.emission = Color(0.95, 0.25, 0.18)
	web_fail_mat.emission_energy_multiplier = 0.9

	var dot_mesh := SphereMesh.new()
	dot_mesh.radius = 0.0024
	dot_mesh.height = 0.0048
	dot_mesh.radial_segments = 8
	dot_mesh.rings = 4

	for i in range(84):
		var mi := MeshInstance3D.new()
		mi.mesh = dot_mesh
		mi.material_override = web_idle_mat
		add_child(mi)
		web_nodes.append(mi)


func _build_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)

	badge_panel = PanelContainer.new()
	badge_panel.position = Vector2(22, 20)
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.06, 0.08, 0.12, 0.86)
	sb.border_color = Color(0.20, 0.85, 0.55, 0.9)
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(10)
	sb.content_margin_left = 16
	sb.content_margin_right = 16
	sb.content_margin_top = 11
	sb.content_margin_bottom = 11
	badge_panel.add_theme_stylebox_override("panel", sb)
	canvas.add_child(badge_panel)

	var vbox := VBoxContainer.new()
	badge_panel.add_child(vbox)

	lbl_title = Label.new()
	lbl_title.add_theme_font_size_override("font_size", 21)
	lbl_title.add_theme_color_override("font_color", Color(0.96, 0.97, 0.99))
	vbox.add_child(lbl_title)

	lbl_phase = Label.new()
	lbl_phase.add_theme_font_size_override("font_size", 14)
	vbox.add_child(lbl_phase)

	lbl_metrics = Label.new()
	lbl_metrics.add_theme_font_size_override("font_size", 14)
	lbl_metrics.add_theme_color_override("font_color", Color(0.84, 0.88, 0.94))
	vbox.add_child(lbl_metrics)

	var bpanel := PanelContainer.new()
	bpanel.position = Vector2(675, 588)
	var bsb := StyleBoxFlat.new()
	bsb.bg_color = Color(0.06, 0.08, 0.12, 0.86)
	bsb.border_color = Color(0.32, 0.44, 0.62, 0.8)
	bsb.set_border_width_all(1)
	bsb.set_corner_radius_all(8)
	bsb.content_margin_left = 14
	bsb.content_margin_right = 14
	bsb.content_margin_top = 10
	bsb.content_margin_bottom = 10
	bpanel.add_theme_stylebox_override("panel", bsb)
	canvas.add_child(bpanel)

	lbl_bench = Label.new()
	lbl_bench.add_theme_font_size_override("font_size", 13)
	lbl_bench.add_theme_color_override("font_color", Color(0.90, 0.93, 0.97))
	bpanel.add_child(lbl_bench)


func _load_trajectories() -> void:
	var path := ProjectSettings.globalize_path("res://trajectories.json")
	if not FileAccess.file_exists(path):
		push_error("Missing trajectories.json")
		return
	data = JSON.parse_string(FileAccess.get_file_as_string(path))
	clips = data.get("clips", [])
	var gd: Dictionary = data.get("plain_gd", {})
	var ind: Dictionary = data.get("intact_direct", {})
	var ned: Dictionary = data.get("intact_nedo", {})
	lbl_bench.text = (
		"72 Held-Out Scenes | 6 Objects | 84-Pt Hand-Web | RoboMoCap CC-BY-4.0\n"
		+ "Plain GD (8):      %4.1f%% clean | %.2f cm SDF | %.0f/84 web | %.2f cm clip\n" % [gd.get("clean_pct", 0), gd.get("pad_sdf_cm", 0), gd.get("web_pts", 0), gd.get("clip_cm", 0)]
		+ "INTACT Direct (0): %4.1f%% clean | %.2f cm SDF | %.0f/84 web | %.2f ms\n" % [ind.get("clean_pct", 0), ind.get("pad_sdf_cm", 0), ind.get("web_pts", 0), ind.get("ms", 0)]
		+ "INTACT + NeDO (8): %4.1f%% clean | %.2f cm SDF | %.0f/84 web | %.2f cm clip | %.1f KB" % [ned.get("clean_pct", 0), ned.get("pad_sdf_cm", 0), ned.get("web_pts", 0), ned.get("clip_cm", 0), data.get("nedo_kb", 0)]
	)


func _apply_shot(sidx: int, t_sec: float) -> void:
	var shot: Array = shot_plan[sidx]
	var cidx: int = mini(int(shot[0]), clips.size() - 1)
	var cam_mode: int = int(shot[1])
	var dur: float = float(shot[2])
	var u0: float = float(shot[3])
	var u1: float = float(shot[4])
	var cam_lbl: String = str(shot[5])

	var clip: Dictionary = clips[cidx]
	var frames: Array = clip["frames"]
	var n_frames := frames.size()

	# Smoothly advance from u0 -> u1 over 82% of shot, hold final pose for last 18%
	var frac := clampf(t_sec / (dur * 0.82), 0.0, 1.0)
	var u := lerpf(u0, u1, frac)
	var f_pos := u * float(n_frames - 1)
	var i0 := int(floor(f_pos))
	var i1 := mini(i0 + 1, n_frames - 1)
	var alpha := f_pos - float(i0)

	var f0: Dictionary = frames[i0]
	var f1: Dictionary = frames[i1]

	if skel != null:
		var bq0: Dictionary = f0["bone_quats"]
		var bq1: Dictionary = f1["bone_quats"]
		for bname in bq0.keys():
			var bidx: int = bone_map.get(bname, -1)
			if bidx >= 0:
				skel.set_bone_pose_rotation(bidx, _q4(bq0[bname]).slerp(_q4(bq1[bname]), alpha))

	var w0: Array = f0["hand_web"]
	var w1: Array = f1["hand_web"]
	var wc: Array = f1["web_contact"]
	var is_nedo: bool = clip.get("is_nedo", false)
	for j in range(84):
		var mi: MeshInstance3D = web_nodes[j]
		mi.position = _v3(w0[j]).lerp(_v3(w1[j]), alpha)
		if f_pos >= 11.5 and int(wc[j]) == 1:
			mi.material_override = web_hit_mat if is_nedo else web_fail_mat
			mi.scale = Vector3(1.3, 1.3, 1.3)
		else:
			mi.material_override = web_idle_mat
			mi.scale = Vector3(0.7, 0.7, 0.7)

	var oc := _v3(clip["obs_center"])
	var oh := _v3(clip["obs_half"])
	obs_node.position = oc
	(obs_node.mesh as BoxMesh).size = oh * 2.0

	var ptype: int = int(clip["prop_type"])
	for pi in range(prop_nodes.size()):
		prop_nodes[pi].visible = (pi == ptype)
	var obj_p := _v3(f0["obj_pos"]).lerp(_v3(f1["obj_pos"]), alpha)
	prop_nodes[ptype].position = obj_p

	# Multi-angle camera control
	var t_norm := clampf(t_sec / dur, 0.0, 1.0)
	if cam_mode == 0:
		# 3/4 studio wide view
		cam.fov = 36.0
		cam.position = Vector3(-0.88, 1.48, 1.24)
		cam.look_at(Vector3(-0.08, 1.08, 0.22), Vector3.UP)
	elif cam_mode == 1:
		# Tight close-up smoothly orbiting around the hand + object!
		cam.fov = 34.0
		var ang := lerpf(-0.65, 0.85, t_norm)  # sweeps from right-front across front to left-front!
		var rad := 0.38
		var target := obj_p + Vector3(-0.02, 0.0, 0.0)
		cam.position = target + Vector3(sin(ang) * rad, 0.13, cos(ang) * rad)
		cam.look_at(target, Vector3.UP)
	else:
		# Top-down angled obstacle clearance & opposing wrap view
		cam.fov = 36.0
		var target := obj_p.lerp(oc, 0.30)
		cam.position = target + Vector3(-0.20, 0.56, 0.34)
		cam.look_at(target, Vector3.UP)

	var m: Dictionary = clip["metrics"]
	lbl_title.text = clip["title"] + "   [" + cam_lbl + "]"
	var phase_str := "PHASE 1: ROBOMOCAP-PRIOR REACH & PRE-SHAPE"
	if f_pos >= 15.5:
		phase_str = "PHASE 3: NeDO-SOLVED LIFT (84-PT WEB LOCKED)" if is_nedo else "PHASE 3: FAILED LIFT"
	elif f_pos >= 11.5:
		phase_str = "PHASE 2: 84-PT HAND-WEB SURFACE WRAP"
	lbl_phase.text = phase_str
	lbl_phase.add_theme_color_override(
		"font_color",
		Color(0.24, 0.94, 0.60) if is_nedo else Color(0.98, 0.42, 0.36)
	)
	lbl_metrics.text = "Pad SDF: %.2f cm  |  Active Web: %.0f/84 pts  |  Clip: %.2f cm  |  Opp Dot: %+.2f" % [
		m["pad_sdf_cm"], m["active_web_pts"], m["clip_cm"], m["opp_dot"]
	]
	var sb: StyleBoxFlat = badge_panel.get_theme_stylebox("panel")
	sb.border_color = Color(0.20, 0.88, 0.56, 0.92) if is_nedo else Color(0.95, 0.30, 0.25, 0.92)


func _process(_delta: float) -> void:
	if clips.is_empty():
		return
	_apply_shot(shot_idx, shot_time)
	shot_time += 1.0 / FPS
	if shot_time >= float(shot_plan[shot_idx][2]):
		shot_time = 0.0
		shot_idx += 1
		if shot_idx >= shot_plan.size():
			get_tree().quit(0)
