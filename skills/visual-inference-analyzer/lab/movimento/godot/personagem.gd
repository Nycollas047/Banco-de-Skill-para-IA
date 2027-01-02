extends CharacterBody3D
## Toca as animações de personagem.glb. animacoes.json diz quais repetem, a que velocidade andam e para que servem.
## A velocidade do corpo e a do passo são a mesma: é isso que deixa o pé parado no chão.

const MISTURA := 0.22            # segundos para passar de uma animação a outra
var ficha: Dictionary
var toca: AnimationPlayer
var osso: Skeleton3D
var solto: PhysicalBoneSimulator3D
var gesto := ""
var comando := Vector2.ZERO      # o teste automático escreve aqui; zero = teclado
var correndo := false
var gestos: Array = []

func _ready() -> void:
	ficha = JSON.parse_string(FileAccess.get_file_as_string("res://animacoes.json"))
	var corpo: Node3D = load("res://personagem.glb").instantiate()
	add_child(corpo)
	toca = corpo.find_children("*", "AnimationPlayer", true, false)[0]
	osso = corpo.find_children("*", "Skeleton3D", true, false)[0]
	for n in ficha:
		toca.get_animation(n).loop_mode = Animation.LOOP_LINEAR if ficha[n].ciclo else Animation.LOOP_NONE
		if ficha[n].papel == "gesto": gestos.append(n)
	toca.animation_finished.connect(func(_n): gesto = "")
	var forma := CollisionShape3D.new()
	forma.shape = CapsuleShape3D.new()
	forma.shape.radius = 0.22
	forma.shape.height = 1.7
	forma.position.y = 0.85
	add_child(forma)
	collision_layer = 2              # chão 1, cápsula 2, ossos 4: misturados, os ossos empurram a cápsula e ele sai voando
	collision_mask = 1
	_montar_ragdoll()
	_tocar(_papel("parado"))

func _papel(qual: String) -> String:
	for n in ficha:
		if ficha[n].papel == qual: return n
	return ""

func _tocar(n: String, ritmo := 1.0) -> void:
	if n == "": return
	toca.speed_scale = ritmo
	if toca.current_animation != n: toca.play(n, MISTURA)

func fazer(n: String) -> void:
	if n == "" or soltou(): return
	gesto = n
	toca.stop(true)
	toca.speed_scale = 1.0
	toca.play(n, 0.12)

func _unhandled_key_input(e: InputEvent) -> void:
	if not e.pressed or e.echo: return
	if e.physical_keycode == KEY_R: soltar(not soltou())
	if e.physical_keycode == KEY_SPACE: fazer(_papel("pular"))
	var i: int = e.physical_keycode - KEY_1
	if i >= 0 and i < gestos.size(): fazer(gestos[i])

func _physics_process(d: float) -> void:
	if soltou(): return
	var v := comando
	var corre := correndo
	if v == Vector2.ZERO:
		var k := func(a, b): return Input.is_physical_key_pressed(a) or Input.is_physical_key_pressed(b)
		v = Vector2(float(k.call(KEY_D, KEY_RIGHT)) - float(k.call(KEY_A, KEY_LEFT)), float(k.call(KEY_S, KEY_DOWN)) - float(k.call(KEY_W, KEY_UP)))
		corre = Input.is_key_pressed(KEY_SHIFT)
		v = v.normalized()
		if get_viewport().get_camera_3d(): v = v.rotated(-get_parent().giro)
	var quero := 0.0
	var anda := _papel("correr" if corre else "andar")
	if v != Vector2.ZERO and gesto == "" and anda != "": quero = ficha[anda].velocidade
	var vel := Vector2(velocity.x, velocity.z).length()
	vel = move_toward(vel, quero, (6.0 if corre else 4.0) * d)
	if v != Vector2.ZERO and gesto == "": rotation.y = lerp_angle(rotation.y, atan2(v.x, v.y), 1.0 - exp(-9.0 * d))
	var frente := global_transform.basis.z
	velocity = Vector3(frente.x * vel, velocity.y - 9.81 * d, frente.z * vel)
	move_and_slide()
	if gesto != "": return
	if vel < 0.15:
		_tocar(_papel("parado"))
	else:
		var qual := _papel("andar")
		var c := _papel("correr")
		if c != "" and vel > (ficha[qual].velocidade + ficha[c].velocidade) / 2.0: qual = c
		_tocar(qual, clampf(vel / ficha[qual].velocidade, 0.4, 1.6))

func meio() -> Vector3:
	return onde_esta("pelvis") if soltou() else global_position + Vector3(0, 0.9, 0)

## Posição da junta no mundo. Solto, quem sabe é o corpo físico: a pose do esqueleto continua a da animação.
func onde_esta(nome: String) -> Vector3:
	var b: PhysicalBone3D = solto.get_node_or_null("fisico_" + nome) if soltou() else null
	if b: return b.global_transform * b.body_offset.affine_inverse().origin
	return osso.global_transform * osso.get_bone_global_pose(osso.find_bone(nome)).origin

func resumo() -> String:
	var s := ""
	for i in gestos.size(): s += "%d %s   " % [i + 1, gestos[i]]
	return s + "\nagora: " + ("corpo solto" if soltou() else toca.current_animation)

# ---------------------------------------------------------------- ragdoll

## osso, até onde vai, raio, quilos, junta: [cone, graus] ou [dobradiça, mínimo, máximo]
const PARTES := [
	["pelvis", "spine_02", 0.11, 11.0, []], ["spine_02", "neck_01", 0.12, 20.0, ["cone", 30.0]], ["head", "", 0.095, 5.0, ["cone", 35.0]],
	["upperarm_l", "lowerarm_l", 0.045, 2.0, ["cone", 75.0]], ["lowerarm_l", "hand_l", 0.038, 1.2, ["dobra", 0.0, 140.0]],
	["upperarm_r", "lowerarm_r", 0.045, 2.0, ["cone", 75.0]], ["lowerarm_r", "hand_r", 0.038, 1.2, ["dobra", 0.0, 140.0]],
	["thigh_l", "calf_l", 0.07, 7.5, ["cone", 55.0]], ["calf_l", "foot_l", 0.05, 3.3, ["dobra", -135.0, 0.0]], ["foot_l", "ball_l", 0.035, 1.0, ["cone", 25.0]],
	["thigh_r", "calf_r", 0.07, 7.5, ["cone", 55.0]], ["calf_r", "foot_r", 0.05, 3.3, ["dobra", -135.0, 0.0]], ["foot_r", "ball_r", 0.035, 1.0, ["cone", 25.0]]]

func _montar_ragdoll() -> void:
	solto = PhysicalBoneSimulator3D.new()
	osso.add_child(solto)
	for p in PARTES:
		var i := osso.find_bone(p[0])
		var de := osso.get_bone_global_rest(i)
		var ate: Vector3 = osso.get_bone_global_rest(osso.find_bone(p[1])).origin if p[1] != "" else de.origin + Vector3(0, 0.16, 0.02)
		var ao_longo := de.affine_inverse() * ate
		var b := PhysicalBone3D.new()
		b.name = "fisico_" + p[0]
		b.bone_name = p[0]
		b.mass = p[3]
		b.linear_damp = 0.1
		b.angular_damp = 1.5
		b.friction = 0.9
		b.collision_layer = 4
		b.collision_mask = 1 | 4
		var eixo := Quaternion(Vector3.UP, ao_longo.normalized())
		b.body_offset = Transform3D(Basis(eixo), ao_longo / 2.0)
		if p[4].size() > 0:
			var giro := Basis(Quaternion(Vector3.RIGHT, ao_longo.normalized()))          # cone: o X da junta é o osso
			if p[4][0] == "dobra": giro = Basis(Vector3(0, 0, -1), Vector3.UP, Vector3.RIGHT)      # dobradiça: o Z da junta é o eixo lado a lado
			b.joint_type = PhysicalBone3D.JOINT_TYPE_CONE if p[4][0] == "cone" else PhysicalBone3D.JOINT_TYPE_HINGE
			b.joint_offset = b.body_offset.affine_inverse() * Transform3D(giro, Vector3.ZERO)
		var forma := CollisionShape3D.new()
		forma.shape = CapsuleShape3D.new()
		forma.shape.radius = p[2]
		forma.shape.height = maxf(ao_longo.length() * 0.95, p[2] * 2.0)
		b.add_child(forma)
		solto.add_child(b)
		if p[4].size() == 0: continue
		if p[4][0] == "cone":
			b.set("joint_constraints/swing_span", p[4][1])
			b.set("joint_constraints/twist_span", 25.0)
		else:
			b.set("joint_constraints/angular_limit_enabled", true)
			b.set("joint_constraints/angular_limit_lower", p[4][1])
			b.set("joint_constraints/angular_limit_upper", p[4][2])

func soltou() -> bool:
	return solto != null and solto.is_simulating_physics()

func soltar(sim: bool, empurrao := Vector3.ZERO) -> void:
	if sim:
		var leva := velocity + empurrao
		toca.pause()
		solto.active = true
		solto.physical_bones_start_simulation()
		for b in solto.get_children(): b.linear_velocity = leva
	else:
		var onde := meio()
		solto.physical_bones_stop_simulation()
		solto.active = false
		global_position = Vector3(onde.x, 0, onde.z)
		velocity = Vector3.ZERO
		gesto = ""
		toca.play(_papel("parado"), 0.5)
