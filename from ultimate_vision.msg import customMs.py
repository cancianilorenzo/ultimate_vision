from ultimate_vision.msg import customMsg as message


#dentro la callback istanzi il messaggio
output = message()


#popoli i campi del messaggio
output.x = coordinate[0]
output.y = coordinate[1]
output.z = coordinate[2]
output.r = roll
output.p = pitch
output.y_1 = yaw
output.type = clss_id
output.gWidth = 1 


#pubblichi il messaggio
pub_model.publish(output)